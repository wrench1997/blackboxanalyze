"""Test Suite for Neural-Guided MCTS AST Remediation and Spring / Gin Framework Semantics."""

import pytest
import torch

from app.agent_bridge import DomainAIToolDispatcher
from app.cpg_engine.framework_semantics import GinGormSemanticAnalyzer, SpringSemanticAnalyzer
from app.cpg_engine.universal_cpg import (
    SupportedLanguage,
    UniversalCPGBuilder,
    UniversalLogicAuditor,
)
from app.neural_mcts_engine import (
    NeuralMCTSRemediator,
    NeuralPolicyValueNet,
    code_to_tensor,
)


# ── Test 1: Spring Boot @Transactional Self-Invocation ────────────────────────

def test_spring_self_invocation_detection():
    java_code = """
    package com.example.service;
    import org.springframework.stereotype.Service;
    import org.springframework.transaction.annotation.Transactional;

    @Service
    public class OrderService {
        public void processOrder(Long orderId) {
            // Self-invocation of transactional method
            this.deductInventoryAndBalance(orderId);
        }

        @Transactional
        public void deductInventoryAndBalance(Long orderId) {
            // DB operations
        }
    }
    """
    builder = UniversalCPGBuilder(java_code, file_path="OrderService.java", language=SupportedLanguage.JAVA)
    graph = builder.build()
    findings = UniversalLogicAuditor.audit(graph)

    rule_ids = [f.rule_id for f in findings]
    assert "SEC-FRAMEWORK-001" in rule_ids, f"Expected SEC-FRAMEWORK-001 in {rule_ids}"


# ── Test 2: Spring Boot Missing Pessimistic Lock in TOCTOU ───────────────────

def test_spring_missing_pessimistic_lock():
    java_code = """
    package com.example.service;
    import org.springframework.stereotype.Service;
    import org.springframework.transaction.annotation.Transactional;

    @Service
    public class AccountService {
        @Transactional
        public void withdraw(Long accountId, Double amount) {
            Account acc = accountRepository.findById(accountId).orElseThrow();
            if (acc.getBalance() < amount) {
                throw new InsufficientFundException();
            }
            acc.setBalance(acc.getBalance() - amount);
            accountRepository.save(acc);
        }
    }
    """
    builder = UniversalCPGBuilder(java_code, file_path="AccountService.java", language=SupportedLanguage.JAVA)
    graph = builder.build()
    findings = UniversalLogicAuditor.audit(graph)

    rule_ids = [f.rule_id for f in findings]
    assert "SEC-FRAMEWORK-002" in rule_ids, f"Expected SEC-FRAMEWORK-002 in {rule_ids}"


# ── Test 2b: Spring Boot @Transactional on Non-Public Method ─────────────────

def test_spring_non_public_transactional():
    java_code = """
    package com.example.service;
    import org.springframework.stereotype.Service;
    import org.springframework.transaction.annotation.Transactional;

    @Service
    public class PaymentService {
        @Transactional
        private void executeInternalTransfer(Long fromId, Long toId, Double amount) {
            // Private transactional method - AOP proxy ignored!
        }
    }
    """
    builder = UniversalCPGBuilder(java_code, file_path="PaymentService.java", language=SupportedLanguage.JAVA)
    graph = builder.build()
    findings = UniversalLogicAuditor.audit(graph)

    rule_ids = [f.rule_id for f in findings]
    assert "SEC-FRAMEWORK-003" in rule_ids, f"Expected SEC-FRAMEWORK-003 in {rule_ids}"


# ── Test 3: GORM Transaction Global Handle Leak ───────────────────────────────

def test_gorm_global_handle_leak():
    go_code = """
    package service
    import "gorm.io/gorm"

    func ProcessOrder(db *gorm.DB, order Order) error {
        return db.Transaction(func(tx *gorm.DB) error {
            // Leaked global db handle instead of tx
            if err := db.Create(&order).Error; err != nil {
                return err
            }
            return nil
        })
    }
    """
    builder = UniversalCPGBuilder(go_code, file_path="order_service.go", language=SupportedLanguage.GO)
    graph = builder.build()
    findings = UniversalLogicAuditor.audit(graph)

    rule_ids = [f.rule_id for f in findings]
    assert "SEC-FRAMEWORK-004" in rule_ids, f"Expected SEC-FRAMEWORK-004 in {rule_ids}"


# ── Test 4: GORM Read-Modify-Write Missing Row Locking Clause ─────────────────

def test_gorm_missing_row_lock():
    go_code = """
    package service
    import "gorm.io/gorm"

    type Account struct {
        ID      uint
        Balance float64
    }

    func DeductBalance(db *gorm.DB, accID uint, amount float64) error {
        var acc Account
        if err := db.Where("id = ?", accID).First(&acc).Error; err != nil {
            return err
        }
        if acc.Balance < amount {
            return errors.New("insufficient")
        }
        acc.Balance = acc.Balance - amount
        return db.Save(&acc).Error
    }
    """
    builder = UniversalCPGBuilder(go_code, file_path="wallet.go", language=SupportedLanguage.GO)
    graph = builder.build()
    findings = UniversalLogicAuditor.audit(graph)

    rule_ids = [f.rule_id for f in findings]
    assert "SEC-FRAMEWORK-005" in rule_ids, f"Expected SEC-FRAMEWORK-005 in {rule_ids}"


# ── Test 5: Gin Handler In-Memory State Race Condition ───────────────────────

def test_gin_in_memory_state_race():
    go_code = """
    package main
    import "github.com/gin-gonic/gin"

    var currentBalance = 1000.0

    func SetupRouter() *gin.Engine {
        r := gin.Default()
        r.POST("/api/withdraw", func(c *gin.Context) {
            amt := 50.0
            if currentBalance >= amt {
                currentBalance -= amt
                c.JSON(200, gin.H{"status": "ok"})
            } else {
                c.JSON(400, gin.H{"status": "insufficient"})
            }
        })
        return r
    }
    """
    builder = UniversalCPGBuilder(go_code, file_path="main.go", language=SupportedLanguage.GO)
    graph = builder.build()
    findings = UniversalLogicAuditor.audit(graph)

    rule_ids = [f.rule_id for f in findings]
    assert "SEC-FRAMEWORK-006" in rule_ids, f"Expected SEC-FRAMEWORK-006 in {rule_ids}"


# ── Test 6: Neural Policy-Value Network Tensor Shapes & Inference ─────────────

def test_neural_policy_value_net_forward():
    net = NeuralPolicyValueNet()
    net.eval()

    sample_code = "func Withdraw(db *sql.DB, accID string) error { ... }"
    tensor = code_to_tensor(sample_code, max_len=64)

    with torch.no_grad():
        policy_logits, state_value = net(tensor)

    assert policy_logits.shape[0] == 1
    assert policy_logits.shape[1] > 0
    assert 0.0 <= float(state_value.item()) <= 1.0


# ── Test 7: Neural MCTS Go Transactional Patch Synthesis ─────────────────────

def test_neural_mcts_go_transaction_patch():
    vulnerable_go = """package main
import "database/sql"
func Withdraw(db *sql.DB, accID string, amount float64) error {
    var bal float64
    err := db.QueryRow("SELECT balance FROM accounts WHERE id = ?", accID).Scan(&bal)
    if err != nil || bal < amount { return err }
    _, err = db.Exec("UPDATE accounts SET balance = balance - ?", amount)
    return err
}"""

    remediator = NeuralMCTSRemediator(max_simulations=10)
    remediated, is_verified, trajectory, metrics = remediator.remediate(vulnerable_go, file_path="withdraw.go")

    assert is_verified, "Neural MCTS should synthesize a verified sound patch"
    assert "FOR UPDATE" in remediated or "tx.Begin" in remediated
    assert metrics["simulations"] <= 10
    assert metrics["remaining_flaws_count"] == 0


# ── Test 8: Neural MCTS GORM Row Lock Synthesis ──────────────────────────────

def test_neural_mcts_gorm_patch():
    vulnerable_gorm = """package service
import "gorm.io/gorm"
func Deduct(db *gorm.DB, accID uint, amount float64) error {
    var acc Account
    err := db.Where("id = ?", accID).First(&acc).Error
    if err != nil || acc.Balance < amount { return err }
    acc.Balance -= amount
    return db.Save(&acc).Error
}"""

    remediator = NeuralMCTSRemediator(max_simulations=10)
    remediated, is_verified, trajectory, metrics = remediator.remediate(vulnerable_gorm, file_path="gorm_service.go")

    assert is_verified
    assert 'clause.Locking{Strength: "UPDATE"}' in remediated


# ── Test 9: DomainAIToolDispatcher Execution with Neural MCTS ────────────────

def test_dispatcher_neural_mcts_remediation():
    code = """package main
import "database/sql"
func Deduct(db *sql.DB, id string, amount float64) error {
    var bal float64
    db.QueryRow("SELECT balance FROM accounts WHERE id = ?", id).Scan(&bal)
    if bal < amount { return errors.New("low") }
    db.Exec("UPDATE accounts SET balance = balance - ?", amount)
    return nil
}"""
    result = DomainAIToolDispatcher.execute_tool(
        "mcts_ast_remediate",
        {"vulnerable_code": code, "rule_id": "SEC-LOGIC-003", "file_path": "deduct.go", "max_search_simulations": 10},
    )

    assert result["status"] == "success"
    assert result["data"]["success"] is True
    assert result["data"]["invariant_verified"] is True
    assert "FOR UPDATE" in result["data"]["remediated_code"] or "tx.Begin" in result["data"]["remediated_code"]


# ── Test 10: IDOR and Unsafe Deserialization Detection (SEC-LOGIC-006 & 008) ─

def test_idor_and_deserialization_rules():
    idor_code = """package main
    func GetUserSecretKey(c *gin.Context) {
        id := c.Query("id")
        key := db.Where("id = ?", id).FindSecretKey()
        c.JSON(200, key)
    }"""
    b1 = UniversalCPGBuilder(idor_code, file_path="api.go", language=SupportedLanguage.GO)
    findings1 = UniversalLogicAuditor.audit(b1.build())
    assert any(f.rule_id == "SEC-LOGIC-006" for f in findings1)

    py_rce_code = """import pickle
def load_data(raw_bytes):
    return pickle.loads(raw_bytes)
"""
    b2 = UniversalCPGBuilder(py_rce_code, file_path="handler.py", language=SupportedLanguage.PYTHON)
    findings2 = UniversalLogicAuditor.audit(b2.build())
    assert any(f.rule_id == "SEC-LOGIC-009" for f in findings2)


# ── Test 11: Negative Test (Safe Clean Code Must Have 0 False Positives) ─────

def test_clean_code_zero_false_positives():
    safe_spring_code = """
    package com.example.service;
    import org.springframework.stereotype.Service;
    import org.springframework.transaction.annotation.Transactional;
    import org.springframework.data.jpa.repository.Lock;
    import jakarta.persistence.LockModeType;

    @Service
    public class SafeAccountService {
        @Transactional
        @Lock(LockModeType.PESSIMISTIC_WRITE)
        public void withdraw(Long accountId, Double amount) {
            if (amount <= 0) throw new IllegalArgumentException();
            Account acc = repository.findByIdForUpdate(accountId);
            if (acc.getBalance() >= amount) {
                acc.setBalance(acc.getBalance() - amount);
                repository.save(acc);
            }
        }
    }
    """
    builder = UniversalCPGBuilder(safe_spring_code, file_path="SafeAccountService.java", language=SupportedLanguage.JAVA)
    findings = UniversalLogicAuditor.audit(builder.build())
    assert len(findings) == 0, f"Expected 0 findings for safe code, got: {[f.rule_id for f in findings]}"


# ── Test 12: Scope Isolation (No Shadowing False Positives) ───────────────────

def test_scope_isolation_no_false_positives():
    safe_java_separate_methods = """
    package com.example.service;
    import org.springframework.stereotype.Service;
    import org.springframework.transaction.annotation.Transactional;

    @Service
    public class IsolatedService {
        public void nonTxMethod() {
            // Does NOT call txMethod internally
            System.out.println("hello");
        }

        @Transactional
        public void txMethod() {
            // Has its own transaction
        }
    }
    """
    builder = UniversalCPGBuilder(safe_java_separate_methods, file_path="IsolatedService.java", language=SupportedLanguage.JAVA)
    findings = UniversalLogicAuditor.audit(builder.build())
    assert not any(f.rule_id == "SEC-FRAMEWORK-001" for f in findings)
