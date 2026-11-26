"""AST-Aware Security Code Tokenizer (Vocab 2048, Seq 256-512).

Vocab Layout (2048):
  0-31    : Special (<PAD>=0, <UNK>=1, <CLS>=2, <SEP>=3, <MASK>=4, <BOS>=5, <EOS>=6)
  32-255  : Language Keywords (go/java/python/ts)
  256-1023: Security & Framework API (Spring/GORM/Gin/Path/SQL)
  1024-1535: Tree-sitter AST Node Types
  1536-2047: BPE-style frequent identifiers (balance/amount/accountId etc) + fallback byte

Usage:
  tokenizer = get_security_tokenizer()
  ids = tokenizer.encode(code_str, max_len=256)
  tensor = tokenizer.encode_to_tensor(code_str)  # [1,256]
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List

VOCAB_SIZE = 2048
DEFAULT_MAX_LEN = 512

# 0-31 Special
SPECIAL_TOKENS = ["<PAD>", "<UNK>", "<CLS>", "<SEP>", "<MASK>", "<BOS>", "<EOS>", "<BYTE_FALLBACK>"]
SPECIAL_IDS = {tok: idx for idx, tok in enumerate(SPECIAL_TOKENS)}
PAD_ID = 0
UNK_ID = 1
CLS_ID = 2
SEP_ID = 3
BYTE_FALLBACK_BASE = 7  # 7 reserved, but we map unknown via hash

# 32-255 Language keywords (multi-lang)
LANG_KEYWORDS = [
    # Go
    "package","import","func","return","var","const","type","struct","interface","map","chan","defer","go","select","case","switch","if","else","for","range","break","continue","nil","true","false","err","error",
    # Java
    "public","private","protected","class","extends","implements","interface","new","this","self","static","final","void","int","long","double","float","boolean","String","Long","Double","throw","throws","try","catch","finally","import","package","extends","super","synchronized","volatile","transient",
    # Python
    "def","class","import","from","as","return","if","elif","else","for","while","try","except","finally","with","raise","assert","pass","break","continue","and","or","not","in","is","lambda","yield","async","await","self","None","True","False",
    # TS/JS
    "function","const","let","var","async","await","return","import","export","class","extends","implements","interface","type","enum","if","else","for","while","try","catch","finally","new","this","super","extends",
    # Common
    "amount","balance","account","accountId","price","quantity","total","stock","inventory","order","user","owner","session","token","path","file","request","response","ctx","c","db","tx","err",
]

# 256-1023 Security & Framework API (core of SEC-LOGIC/FRAMEWORK)
SECURITY_APIS = [
    # Spring
    "@Transactional","@Service","@Controller","@RestController","@Repository","@Autowired","@Lock","LockModeType.PESSIMISTIC_WRITE","PESSIMISTIC_WRITE","PESSIMISTIC_READ","Isolation.SERIALIZABLE","rollbackFor","findById","findByIdForUpdate","save","update","setBalance","getBalance","setStock","getStock",
    # GORM / Go SQL
    "gorm.DB","gorm.io/gorm","gorm.io/gorm/clause","clause.Locking","Strength: \"UPDATE\"","Strength: 'UPDATE'","db.Where","db.First","db.Find","db.Save","db.Update","db.Transaction","db.Begin","tx.Begin","tx.QueryRow","tx.Exec","tx.Commit","tx.Rollback","db.QueryRow","db.Exec","SELECT","FROM","WHERE","FOR UPDATE","UPDATE","INSERT","DELETE",
    # Path
    "filepath.Abs","filepath.Clean","filepath.Join","os.path.realpath","os.path.abspath","path.resolve","path.normalize","toRealPath","getCanonicalPath","startsWith","hasPrefix","File","FileInputStream","readAllBytes","open","read","readfile",
    # Gin / Web
    "gin.Context","gin.Engine","gin.Default","c.Query","c.Param","c.PostForm","c.ShouldBindJSON","c.JSON","c.AbortWithStatus","MustGet","currentUser","user_id","owner","session","auth.uid",
    # Deserialization / Exec
    "pickle.loads","yaml.load","readObject","ObjectInputStream","unserialize","gob.NewDecoder","system","exec","exec.Command","runtime.getRuntime().exec",
    # Guards / Sanitizers
    "if amount <= 0","if quantity <= 0","> 0",">0",">= 1","whitelist","re.fullmatch","html.escape","bleach.clean",
    # Common vuln tokens
    "../","..\\","%253C","%252e","SELECT balance","balance -","price *","quantity",
]

# 1024-1535 AST node types (Tree-sitter)
AST_NODE_TYPES = [
    "function_declaration","method_declaration","function_definition","method_definition","constructor_declaration","lambda_expression","arrow_function",
    "assignment","assignment_expression","assignment_statement","short_var_declaration","variable_declaration","local_variable_declaration","field_declaration",
    "call_expression","method_invocation","invocation_expression","call","member_expression","property_identifier","identifier","field_identifier","type_identifier",
    "if_statement","if_expression","for_statement","while_statement","return_statement","expression_statement","block","parameter_list","argument_list",
    "string_literal","number_literal","boolean_literal","null_literal","binary_expression","unary_expression","update_expression","object_creation_expression",
    "import_declaration","package_declaration","class_declaration","interface_declaration","annotation","decorator","parameter","argument",
    # synthetic
    "GUARD_COND","STATE_MUTATION","SINK_OPERATION","SOURCE_INPUT","SANITIZER_CALL","DECODER_CALL","LOCK_CONTEXT","CALL_EXPR",
]

# 1536-2047 Frequent identifiers (BPE-like) - collected from 20k samples + common code
FREQUENT_IDENTIFIERS = [
    "Account","AccountService","OrderService","PaymentService","IsolatedService","Transfer","Withdraw","Deduct","Process","ApplyCoupon","GetUser","GetObject","UpdateOrder","CalculateCart","ParseCheckout","WithdrawJuliet","TransferFunds","Checkout","processPayment","getBalance","setBalance","accountRepository","product_catalog","canonical","prod_sku","bank_stmt","accID","fromID","toID","fromAcc","toAcc","id","code","path","amount","quantity","unit_price","total","balance","stock","quota","inventory","fund","credit","wallet","coupon","secret","key","data","payload","raw","decoded","clean","safe","vulnerable","bad","good","cwe","badMethod","goodMethod","jwt","gin","grpc","sql","db","tx","repo","service","controller","handler","middleware",
]

def _build_vocab() -> Dict[str, int]:
    vocab: Dict[str, int] = {}
    # 0-31 special
    for tok, idx in SPECIAL_IDS.items():
        vocab[tok] = idx
    # reserve 8-31 for future special
    for i in range(len(SPECIAL_TOKENS), 32):
        vocab[f"<RESERVED_{i}>"] = i
    cur = 32
    for tok in LANG_KEYWORDS:
        if tok not in vocab and cur < 256:
            vocab[tok] = cur; cur+=1
    cur = 256
    for tok in SECURITY_APIS:
        if tok not in vocab and cur < 1024:
            vocab[tok] = cur; cur+=1
    cur = 1024
    for tok in AST_NODE_TYPES:
        if tok not in vocab and cur < 1536:
            vocab[tok] = cur; cur+=1
    cur = 1536
    for tok in FREQUENT_IDENTIFIERS:
        if tok not in vocab and cur < 2048:
            vocab[tok] = cur; cur+=1
    # Fill remainder with BPE-like subwords from frequent identifiers splitted
    # Ensure vocab size exactly 2048 - fallback to hash bucket for OOV
    while len(vocab) < 2048:
        vocab[f"<SUB_{len(vocab)}>"] = len(vocab)
    return vocab

_VOCAB = _build_vocab()
_INV_VOCAB = {v:k for k,v in _VOCAB.items()}

# Build trie for longest-match tokenization of multi-word APIs
_SORTED_TOKENS = sorted([t for t in _VOCAB.keys() if t not in SPECIAL_TOKENS and not t.startswith("<")], key=len, reverse=True)
_TOKEN_PATTERN = re.compile(r"""(@\w+|\w+::\w+|\w+\.\w+|\w+|[^\s\w])""")

class SecurityCodeTokenizer:
    def __init__(self, vocab: Dict[str, int] = None, max_len: int = DEFAULT_MAX_LEN):
        self.vocab = vocab or _VOCAB
        self.max_len = max_len
        self.vocab_size = VOCAB_SIZE

    def encode(self, code: str, max_len: int = None, add_cls_sep: bool = True) -> List[int]:
        L = max_len or self.max_len
        # 1. Try longest-match for security APIs (keep e.g., @Transactional as one token)
        tmp = code
        # Replace longest API tokens with placeholder to avoid splitting
        placeholder_map = {}
        for idx, api in enumerate(_SORTED_TOKENS):
            if len(api) < 3: continue
            if api in tmp:
                ph = f" __API_{idx}__ "
                placeholder_map[ph.strip()] = self.vocab[api]
                tmp = tmp.replace(api, ph)
        # 2. Basic word/symbol split
        raw_parts = _TOKEN_PATTERN.findall(tmp)
        ids: List[int] = []
        if add_cls_sep:
            ids.append(CLS_ID)
        for part in raw_parts:
            if part.startswith("__API_"):
                ids.append(placeholder_map[part])
            elif part in self.vocab:
                ids.append(self.vocab[part])
            elif part.lower() in self.vocab:
                ids.append(self.vocab[part.lower()])
            else:
                # BPE fallback: split camelCase/snake and hash to 1536-2047
                sub_tokens = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|\d+|_", part)
                if sub_tokens and len(part) > 2:
                    for sub in sub_tokens:
                        if sub in self.vocab:
                            ids.append(self.vocab[sub])
                        elif sub.lower() in self.vocab:
                            ids.append(self.vocab[sub.lower()])
                        else:
                            # deterministic hash to subword bucket 1536-2047
                            h = hash(sub.lower()) % (2048-1536)
                            ids.append(1536 + h)
                else:
                    # single char fallback to byte fallback bucket 7 is PAD, use UNK or hash
                    if part in self.vocab:
                        ids.append(self.vocab[part])
                    else:
                        ids.append(UNK_ID)
            if len(ids) >= L-1:  # reserve SEP
                break
        if add_cls_sep:
            ids.append(SEP_ID)
        # pad/truncate
        if len(ids) < L:
            ids += [PAD_ID] * (L - len(ids))
        else:
            ids = ids[:L]
            ids[-1] = SEP_ID
        return ids

    def encode_to_tensor(self, code: str, max_len: int = None):
        import torch
        ids = self.encode(code, max_len=max_len)
        return torch.tensor([ids], dtype=torch.long)

    def decode(self, ids: List[int]) -> str:
        return " ".join(_INV_VOCAB.get(i, "<UNK>") for i in ids if i != PAD_ID)

_singleton = None
def get_security_tokenizer() -> SecurityCodeTokenizer:
    global _singleton
    if _singleton is None:
        _singleton = SecurityCodeTokenizer()
    return _singleton
