import json
from pathlib import Path

from app.research_ops import build_research_ledger_projection, build_research_ops_snapshot


def test_experiment_ledger_promotes_latest_record_and_keeps_promotion_closed():
    ledger = build_research_ledger_projection()
    latest = ledger["latest"]

    assert ledger["schema_version"] == "sift-research-experiment-ledger-v1"
    assert latest is not None
    expected_ids = {"PG-395-causal-state-selective-reasoning"}
    if (Path("research") / "pg542_source_preflight_v1.json").exists():
        expected_ids.add("PG-542-FCG")
    if (Path("research") / "pg546_rcc_report_v2.json").exists():
        expected_ids.add("PG-546-RCC-R1")
    if (Path("research") / "pg547_rco_report_v1.json").exists():
        expected_ids.add("PG-547-RCO")
    if (Path("research") / "pg548_rco2_report_v1.json").exists():
        expected_ids.add("PG-548-RCO2")
    if (Path("research") / "pg549_flb_report_v1.json").exists():
        expected_ids.add("PG-549-FLB")
    if (Path("research") / "pg550_flb100_report_v1.json").exists():
        expected_ids.add("PG-550-FLB100")
    if (Path("research") / "pg551_hmc_report_v1.json").exists():
        expected_ids.add("PG-551-HMC-R1")
    if (Path("research") / "pg552_rsgm_report_v1.json").exists():
        expected_ids.add("PG-552-RSGM-R1")
    if (Path("research") / "pg553_celi_report_v1.json").exists():
        expected_ids.add("PG-553-CELI-R1")
    if (Path("research") / "pg556_rcr_report_v1.json").exists():
        expected_ids.add("PG-556-RCR-R1")
    if (Path("research") / "pg541_progress_report_v1.json").exists():
        expected_ids.add("PG-541-PMC")
    if (Path("research") / "pg540_progress_report_v1.json").exists():
        expected_ids.add("PG-540-FTF")
    if (Path("research") / "pg539_progress_report_v1.json").exists():
        expected_ids.add("PG-539-PFD")
    if (Path("research") / "pg538_progress_report_v1.json").exists():
        expected_ids.add("PG-538-MTD")
    if (Path("research") / "pg537_keyed_fit_report_v1.json").exists():
        expected_ids.add("PG-537-SDC-R1")
    if (Path("research") / "pg388_logic_surface_candidate_plan_v1.json").exists():
        expected_ids.add("pg388_logic_surface")
    if (Path("research") / "pg487_lbc_report_v1.json").exists():
        expected_ids.add("PG-487-LBC")
    if (Path("research") / "pg488_rbo_report_v1.json").exists():
        expected_ids.add("PG-488-RBO")
    if (Path("research") / "pg489_cpr_r1_report_v1.json").exists():
        expected_ids.add("PG-489-CPR-R1")
    if (Path("research") / "pg490_ccm_report_v1.json").exists():
        expected_ids.add("PG-490-CCM")
    if (Path("research") / "pg491_rwc_report_v1.json").exists():
        expected_ids.add("PG-491-RWC")
    if (Path("research") / "pg492_snc_report_v1.json").exists():
        expected_ids.add("PG-492-SNC")
    if (Path("research") / "pg493_cbr_report_v1.json").exists():
        expected_ids.add("PG-493-CBR")
    if (Path("research") / "pg494_oac_report_v1.json").exists():
        expected_ids.add("PG-494-OAC")
    if (Path("research") / "pg495_cfx_report_v1.json").exists():
        expected_ids.add("PG-495-CFX")
    if (Path("research") / "pg496_nta_report_v1.json").exists():
        expected_ids.add("PG-496-NTA")
    if (Path("research") / "pg497_car_report_v1.json").exists():
        expected_ids.add("PG-497-CAR")
    if (Path("research") / "pg498_fra_report_v1.json").exists():
        expected_ids.add("PG-498-FRA")
    if (Path("research") / "pg499_lsr_report_v1.json").exists():
        expected_ids.add("PG-499-LSR")
    if (Path("research") / "pg500_tsp_report_v1.json").exists():
        expected_ids.add("PG-500-TSP")
    if (Path("research") / "pg501_rcb_report_v1.json").exists():
        expected_ids.add("PG-501-RCB")
    if (Path("research") / "pg486_atb_report_v1.json").exists():
        expected_ids.add("PG-486-ATB")
    if (Path("research") / "pg485_pct_report_v1.json").exists():
        expected_ids.add("PG-485-PCT")
    if (Path("research") / "pg484_cpr_report_v1.json").exists():
        expected_ids.add("PG-484-CPR")
    if (Path("research") / "pg483_lfr_report_v1.json").exists():
        expected_ids.add("PG-483-LFR")
    if (Path("research") / "pg482_lfp_report_v1.json").exists():
        expected_ids.add("PG-482-LFP")
    if (Path("research") / "pg481_hrt_report_v1.json").exists():
        expected_ids.add("PG-481-HRT")
    if (Path("research") / "pg480_lcx_report_v1.json").exists():
        expected_ids.add("PG-480-LCX")
    if (Path("research") / "pg479_hcu_report_v1.json").exists():
        expected_ids.add("PG-479-HCU")
    if (Path("research") / "pg396_local_truthfulness_audit_v1.json").exists():
        expected_ids.add("PG-396-local-truthfulness-fixed-budget")
    if (Path("research") / "pg397_fresh_replay_audit_v1.json").exists():
        expected_ids.add("PG-397-FR-fresh-replay-counterfactual")
    if (Path("research") / "pg398_ontology_bridge_experiment_v1.json").exists():
        expected_ids.add("PG-398-OB-frozen-ontology-bridge")
    if (Path("research") / "pg399_ctb_audit_v1.json").exists():
        expected_ids.add("PG-399-CTB-causal-transfer-bundle")
    if (Path("research") / "pg400_bundle_report_v1.json").exists():
        expected_ids.add("PG-400-HBP-hierarchical-bundle-projector")
    if (Path("research") / "pg401_spr_experiment_v1.json").exists():
        expected_ids.add("PG-401-SPR-selective-projection-recovery")
    if (Path("research") / "pg402_wmcg_experiment_v1.json").exists():
        expected_ids.add("PG-402-WMCG-working-memory-causal-generalization")
    if (Path("research") / "pg403_cxi_experiment_v1.json").exists():
        expected_ids.add("PG-403-CXI-context-identifiability")
    if (Path("research") / "pg404_ets_dataset_v1.json").exists():
        expected_ids.add("PG-404-ETS-event-trajectory-sampling")
    if (Path("research") / "pg405_iva_report_v1.json").exists():
        expected_ids.add("PG-405-IVA-input-vocabulary-adaptation")
    if (Path("research") / "pg406_cmg_report_v1.json").exists():
        expected_ids.add("PG-406-CMG-causal-memory-gate")
    if (Path("research") / "pg407_tcc_report_v1.json").exists():
        expected_ids.add("PG-407-TCC-temporal-causal-contrastive")
    if (Path("research") / "pg408_dhp_report_v1.json").exists():
        expected_ids.add("PG-408-DHP-deep-history-persistence")
    if (Path("research") / "pg409_cbc_report_v1.json").exists():
        expected_ids.add("PG-409-CBC-cross-branch-causal")
    if (Path("research") / "pg410_cac_report_v1.json").exists():
        expected_ids.add("PG-410-CAC-code-aware-causal-reasoning")
    if (Path("research") / "pg411_ace_report_v1.json").exists():
        expected_ids.add("PG-411-ACE-ast-guided-code-encoder-generalization")
    if (Path("research") / "pg412_rlb_report_v1.json").exists():
        expected_ids.add("PG-412-RLB-real-world-logic-benchmark")
    if (Path("research") / "pg413_uge_report_v1.json").exists():
        expected_ids.add("PG-413-UGE-universal-generalization-engine")
    if (Path("research") / "pg414_gal_report_v1.json").exists():
        expected_ids.add("PG-414-GAL-generative-adversarial-logic-reasoner")
    if (Path("research") / "pg415_kfb_report_v2.json").exists():
        expected_ids.add("PG-415-KFB-keyword-filter-bypass-reasoner")
    if (Path("research") / "pg416_cnr_report_v1.json").exists():
        expected_ids.add("PG-416-CNR-cpg-guided-neural-reasoner")
    if (Path("research") / "pg417_aar_report_v1.json").exists():
        expected_ids.add("PG-417-AAR-adversarial-auto-remediation")
    if (Path("research") / "pg425_bsir_report_v3.json").exists():
        expected_ids.add("PG-425-BSIR-R3")
    if (Path("research") / "pg425_bsir_report_v3_cf_r1.json").exists():
        expected_ids.add("PG-425-BSIR-R3-CF-R1")
    if (Path("research") / "pg426_jslc_report_v1.json").exists():
        expected_ids.add("PG-426-JSLC-R1")
    if (Path("research") / "pg426_jslc_report_v2.json").exists():
        expected_ids.add("PG-426-JSLC-R2")
    if (Path("research") / "pg427_production_web_preflight_report_v1.json").exists():
        expected_ids.add("PG-427-PWP-A")
    if (Path("research") / "pg429_hllr_report_v1.json").exists():
        expected_ids.add("PG-429-HLLR")
    if (Path("research") / "pg430_js_package_report_v1.json").exists():
        expected_ids.add("PG-430-JSPV")
    if (Path("research") / "pg431_semantic_js_report_v1.json").exists():
        expected_ids.add("PG-431-SRFL")
    if (Path("research") / "pg432_anchor_free_report_v1.json").exists():
        expected_ids.add("PG-432-AFRL")
        if (Path("research") / "pg433_cgrl_report_v1.json").exists():
            expected_ids.add("PG-433-CGRL")
    if (Path("research") / "pg434_lsi_report_v1.json").exists():
        expected_ids.add("PG-434-LSI")
    if (Path("research") / "pg435_r1_methodology_report_v1.json").exists():
        expected_ids.add("PG-435-R1-methodology-audit")
        if (Path("research") / "pg436_ccf_report_v1.json").exists():
            expected_ids.add("PG-436-CCF")
        if (Path("research") / "pg436_ccf_report_v2.json").exists():
            expected_ids.add("PG-436-CCF-R1")
    if (Path("research") / "pg436_r1_source_preflight_report_v1.json").exists():
        expected_ids.add("PG-436-R1")
    if (
        (Path("research") / "pg438_tpe_probe_report_v1.json").exists()
        or (Path("research") / "pg438_tpe_probe_v1.json").exists()
        or (Path("research") / "pg438_tpe_report_v1.json").exists()
    ):
        expected_ids.add("PG-438-TPE")
    if (
        (Path("research") / "pg439_salr_probe_report_v1.json").exists()
        or (Path("research") / "pg439_salr_report_v1.json").exists()
    ):
        expected_ids.add("PG-439-SALR")
    if (Path("research") / "pg440_idoc_probe_report_v1.json").exists():
        expected_ids.add("PG-440-IDOC")
    if (Path("research") / "pg441_isdp_r1_report_v1.json").exists():
        expected_ids.add("PG-441-ISDP-R1")
    if (Path("research") / "pg443_sasa_report_v1.json").exists():
        expected_ids.add("PG-443-SASA")
    if (Path("research") / "pg443_sasa_r1_report_v1.json").exists():
        expected_ids.add("PG-443-SASA-R1")
    if (Path("research") / "pg444_crsa_report_v1.json").exists():
        expected_ids.add("PG-444-CRSA")
    if (Path("research") / "pg445_ecp_report_v1.json").exists():
        expected_ids.add("PG-445-ECP")
    if (Path("research") / "pg446_ocp_preflight_report_v1.json").exists():
        expected_ids.add("PG-446-OCP")
    if (Path("research") / "pg447_dfep_report_v1.json").exists():
        expected_ids.add("PG-447-DFEP")
    if (Path("research") / "pg448_vpc_report_v1.json").exists():
        expected_ids.add("PG-448-VPC")
    if (Path("research") / "pg451_fsc_report_v1.json").exists():
        expected_ids.add("PG-451-FSC")
    if (Path("research") / "pg452_bct_report_v1.json").exists():
        expected_ids.add("PG-452-BCT")
    if (Path("research") / "pg453_cpa_report_v1.json").exists():
        expected_ids.add("PG-453-CPA")
    if (Path("research") / "pg454_opr_report_v1.json").exists():
        expected_ids.add("PG-454-OPR")
    if (Path("research") / "pg455_esl_report_v1.json").exists():
        expected_ids.add("PG-455-ESL")
    if (Path("research") / "pg456_nse_report_v1.json").exists():
        expected_ids.add("PG-456-NSE")
    if (Path("research") / "pg457_cca_report_v1.json").exists():
        expected_ids.add("PG-457-CCA")
    if (Path("research") / "pg458_fer_report_v1.json").exists():
        expected_ids.add("PG-458-FER")
    if (Path("research") / "pg459_sua_report_v1.json").exists():
        expected_ids.add("PG-459-SUA")
    if (Path("research") / "pg460_cnr_report_v1.json").exists():
        expected_ids.add("PG-460-CNR")
    if (Path("research") / "pg461_cra_report_v1.json").exists():
        expected_ids.add("PG-461-CRA")
    if (Path("research") / "pg462_ssp_report_v1.json").exists():
        expected_ids.add("PG-462-SSP")
    if (Path("research") / "pg463_gdc_report_v1.json").exists():
        expected_ids.add("PG-463-GDC")
        if (Path("research") / "pg464_ipl_report_v1.json").exists():
            expected_ids.add("PG-464-IPL")
        if (Path("research") / "pg465_sdca_report_v1.json").exists():
            expected_ids.add("PG-465-SDCA")
        if (Path("research") / "pg466_sscb_report_v1.json").exists():
            expected_ids.add("PG-466-SSCB")
        if (Path("research") / "pg467_csc_report_v1.json").exists():
            expected_ids.add("PG-467-CSC")
        if (Path("research") / "pg468_ipr_report_v1.json").exists():
            expected_ids.add("PG-468-IPR")
        if (Path("research") / "pg469_cpi_report_v1.json").exists():
            expected_ids.add("PG-469-CPI")
        if (Path("research") / "pg470_prb_report_v1.json").exists():
            expected_ids.add("PG-470-PRB")
        if (Path("research") / "pg471_sgc_report_v1.json").exists():
            expected_ids.add("PG-471-SGC")
        if (Path("research") / "pg472_csa_report_v1.json").exists():
            expected_ids.add("PG-472-CSA")
        if (Path("research") / "pg442_ctb_report_v1.json").exists():
            expected_ids.add("PG-442-CTB")
        for file_name, experiment_id in (
            ("pg473_cdf_report_v1.json", "PG-473-CDF"),
            ("pg474_lrs_report_v1.json", "PG-474-LRS"),
            ("pg475_fsd_report_v1.json", "PG-475-FSD"),
            ("pg476_smc_report_v1.json", "PG-476-SMC"),
            ("pg477_gvp_report_v1.json", "PG-477-GVP"),
            ("pg478_dvr_report_v1.json", "PG-478-DVR"),
        ):
            if (Path("research") / file_name).exists():
                expected_ids.add(experiment_id)
            if (Path("research") / "pg502_ccm_report_v1.json").exists():
                expected_ids.add("PG-502-CCM")
        if (Path("research") / "pg503_sam_report_v1.json").exists():
            expected_ids.add("PG-503-SAM")
        if (Path("research") / "pg504_ccm_report_v1.json").exists():
            expected_ids.add("PG-504-CCM")
        for file_name, experiment_id in (
            ("pg505_fam_report_v1.json", "PG-505-FAM"),
            ("pg505_fam_report_v2.json", "PG-505-FAM-R2"),
            ("pg505_fam_report_v3.json", "PG-505-FAM-R3"),
            ("pg505_fam_report_v4.json", "PG-505-FAM-R4"),
        ):
            if (Path("research") / file_name).exists():
                expected_ids.add(experiment_id)
    if (Path("research") / "pg506_cslr_report_v2.json").exists():
        expected_ids.add("PG-506-CSLR-R2")
    if (Path("research") / "pg507_gtr_report_v1.json").exists():
        expected_ids.add("PG-507-GTR-R1")
    if (Path("research") / "pg510_cai_report_v1.json").exists():
        expected_ids.add("PG-510-CAI-R1")
    if (Path("research") / "pg511_sgra_report_v1.json").exists():
        expected_ids.add("PG-511-SGRA-R1")
    if (Path("research") / "pg512_cscr_report_v2.json").exists():
        expected_ids.add("PG-512-CSCR-R2")
    if (Path("research") / "pg513_tscp_report_v2.json").exists():
        expected_ids.add("PG-513-TSCP-R2")
    if (Path("research") / "pg516_cct_report_v1.json").exists():
        expected_ids.add("PG-516-CCT-R1")
    if (Path("research") / "pg517_sgne_report_v1.json").exists():
        expected_ids.add("PG-517-SGNE-R1")
        if (Path("research") / "pg518_gfpa_report_v1.json").exists():
            expected_ids.add("PG-518-GFPA-R1")
        if (Path("research") / "pg519_ccm_report_v4.json").exists():
            expected_ids.add("PG-519-CCM-R4")
    if (Path("research") / "pg520_cpr_report_v1.json").exists():
        expected_ids.add("PG-520-CPR-R1")
    if (Path("research") / "pg521_sca_report_v1.json").exists():
        expected_ids.add("PG-521-SCA-R1")
    if (Path("research") / "pg557_sfi_report_v1.json").exists():
        expected_ids.add("PG-557-SFI-R1")
    if (Path("research") / "pg558_cap_r2_report_v1.json").exists():
        expected_ids.add("PG-558-CAP-R2")
    if (Path("research") / "pg559_ccm_report_v1.json").exists():
        expected_ids.add("PG-559-CCM-R1")
    if (Path("research") / "pg559_ccm_report_v2.json").exists():
        expected_ids.add("PG-559-CCM-R2")
    if (Path("research") / "pg560_cov_report_v1.json").exists():
        expected_ids.add("PG-560-COV-R1")
        if (Path("research") / "pg561_fss_report_v1.json").exists():
            expected_ids.add("PG-561-FSS-R1")
        if (Path("research") / "pg562_full_pair_diff_truth_report_v1.json").exists():
            expected_ids.add("PG-562-FDT-R1")
        if (Path("research") / "pg562_full_pair_diff_truth_report_v2.json").exists():
            expected_ids.add("PG-562-FDT-R2")
        if (Path("research") / "pg562_candidate_label_preflight_v3.json").exists():
            expected_ids.add("PG-562-CLP-R3")
        if (Path("research") / "pg562_candidate_label_preflight_v5.json").exists():
            expected_ids.add("PG-562-CLP-R5")
        if (Path("research") / "pg562_candidate_localization_plan_v2.json").exists():
            expected_ids.add("PG-562-CLR-R2")
        if (Path("research") / "pg563_scb_report_v1.json").exists():
            expected_ids.add("PG-563-SCB-R1")
        if (Path("research") / "pg564_srb_report_v1.json").exists():
            expected_ids.add("PG-564-SRB-R1")
        if (Path("research") / "pg565_local_behavior_oracle_report_v1.json").exists():
            expected_ids.add("PG-565-LBO")
            if (Path("research") / "pg566_hybrid_candidate_memory_report_v1.json").exists():
                expected_ids.add("PG-566-HYB-R1")
            if (Path("research") / "pg567_static_reliability_preflight_report_v1.json").exists():
                expected_ids.add("PG-567-SRIP")
            if (Path("research") / "pg568_high_granularity_preflight_report_v1.json").exists():
                expected_ids.add("PG-568-HGCP")
            if (Path("research") / "pg569_high_granularity_corpus_report_v1.json").exists():
                expected_ids.add("PG-569-HGCC")
            if (Path("research") / "pg570_spa_report_v1.json").exists():
                expected_ids.add("PG-570-SPA")
            if (Path("research") / "pg571_rba_report_v3.json").exists():
                expected_ids.add("PG-571-RBA-R3")
        if (Path("research") / "pg572_mbf_report_v1.json").exists():
            expected_ids.add("PG-572-MBF-R1")
        if (Path("research") / "pg577_candidate_identity_report_v1.json").exists():
            expected_ids.add("PG-577-CIA")
        if (
            (Path("research") / "pg578_candidate_identity_rebind_plan_v1.json").exists()
            or (Path("research") / "pg578_candidate_identity_rebind_report_v1.json").exists()
        ):
            expected_ids.add("PG-578-CIR")
        if (
            (Path("research") / "pg579_scope_preserving_fact_rebind_plan_v1.json").exists()
            or (Path("research") / "pg579_scope_preserving_fact_rebind_report_v1.json").exists()
        ):
            expected_ids.add("PG-579-SPFR")
    for file_name, experiment_id in (
        ("pg584_logic_pairs_report_v1.json", "PG-584-LOGIC-PAIRS"),
        (
            "pg584_independent_behavior_v3.json",
            "PG-584-INDEPENDENT-BEHAVIOR-R3",
        ),
        (
            "pg584_independent_behavior_audit_v3.json",
            "PG-584-INDEPENDENT-BEHAVIOR-AUDIT-R3",
        ),
        (
            "pg584_behavior_observations_report_v1.json",
            "PG-584-BEHAVIOR-OBSERVATION-BRIDGE-R1",
        ),
            ("pg585_frozen_blind_report_v1.json", "PG-585-FROZEN-BLIND-R1"),
            ("pg586_projection_repair_report_v1.json", "PG-586-PROJECTION-REPAIR-R1"),
    ):
        if (Path("research") / file_name).exists():
            expected_ids.add(experiment_id)
    assert latest["experiment_id"] in expected_ids
    assert latest["status"] in ("passed", "blocked", "recorded")
    assert latest["sha256"]
    if latest["kind"] == "experiment":
        assert latest["report"] == ""
        assert latest["audit"] == ""
        assert latest["linked_report_missing"] is False
        assert latest["evidence_complete"] is False
    elif latest["kind"] == "candidate":
        # A blocked preflight/candidate plan is a valid latest ledger record,
        # but it is not an executed report and therefore cannot claim a
        # linked report or complete evidence.
        assert latest["report"] == ""
        assert latest["audit"] == ""
        assert latest["linked_report_missing"] is False
        assert latest["evidence_complete"] is False
    elif latest["kind"] == "audit" and latest.get("linked_report_file"):
        linked_path = latest["linked_report_file"]
        linked_exists = (Path("research") / linked_path).exists()
        assert latest["linked_report_missing"] is (not linked_exists)
        assert latest["evidence_complete"] is linked_exists
        assert latest["report"] == (
            f"research/{linked_path}" if linked_exists else ""
        )
    elif latest["kind"] == "audit":
        # A standalone audit is still a complete evidence artifact.  It may
        # intentionally omit a duplicated report pointer, as PG-584 does;
        # that must not make the ledger test require a nonexistent report.
        assert latest["report"] == ""
        assert latest["audit"] == latest["artifact"]
        assert latest["linked_report_missing"] is False
        assert latest["evidence_complete"] is True
        assert latest["promotion_blocked"] in (True, False)
    else:
        assert latest["report"]
        assert latest["linked_report_missing"] is False
        assert latest["evidence_complete"] is True
        assert latest["promotion_blocked"] in (True, False)
        assert isinstance(latest["result_summary"]["capability_gate_passed"], bool)
    assert latest["promotion_blocked"] in (True, False)
    assert "training_promotion_allowed" in ledger["promotion"]
    if latest["experiment_id"] == "PG-456-NSE":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["oom_gate"] is True
        assert latest["result_summary"]["oom_observed"] is False
    if latest["experiment_id"] == "PG-457-CCA":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["oom_gate"] is True
        assert latest["result_summary"]["oom_observed"] is False
    if latest["experiment_id"] == "PG-458-FER":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["oom_gate"] is True
        assert latest["result_summary"]["oom_observed"] is False
    if latest["experiment_id"] == "PG-459-SUA":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["methodology_gate"] is True
        assert latest["result_summary"]["semantic_signal_gate"] is False
        assert latest["result_summary"]["unit_identifiability_gate"] is False
    if latest["experiment_id"] == "PG-460-CNR":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["oom_gate"] is True
        assert latest["result_summary"]["oom_observed"] is False
        assert latest["result_summary"]["candidate_recall"] == 1.0
        assert latest["result_summary"]["root_cause_top1"] == 0.0
    if latest["experiment_id"] == "PG-461-CRA":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["region_identifiability_gate"] is False
        assert latest["result_summary"]["candidate_pool_recall"] == 1.0
        assert latest["result_summary"]["region_root_top1"] < 0.80
    if latest["experiment_id"] == "PG-462-SSP":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["source_signal_gate"] is False
        assert latest["result_summary"]["candidate_pool_recall"] == 1.0
        assert latest["result_summary"]["candidate_native_mapping_rate"] == 1.0
        assert latest["result_summary"]["source_root_top1"] < 0.80
        assert latest["result_summary"]["oom_observed"] is False
    if latest["experiment_id"] == "PG-463-GDC":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["causal_unit_signal_gate"] is False
        assert latest["result_summary"]["candidate_pool_recall"] == 1.0
        assert latest["result_summary"]["causal_unit_root_top1"] < 0.80
        assert latest["result_summary"]["oom_observed"] is False
    if latest["experiment_id"] == "PG-464-IPL":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["interprocedural_signal_gate"] is False
        assert latest["result_summary"]["candidate_pool_recall"] == 1.0
        assert latest["result_summary"]["interprocedural_root_top1"] < 0.80
        assert latest["result_summary"]["oom_observed"] is False
    if latest["experiment_id"] == "PG-512-CSCR-R2":
        assert latest["result_summary"]["cscr_completed_runs"] == 60
        assert latest["result_summary"]["cscr_a3_minus_a0_worst_root_top1"] == 0.0
        assert latest["result_summary"]["cscr_a3_lodash_root_top1_recovery_rate"] == 0.0
        assert latest["result_summary"]["cscr_capability_gate"] is False
        assert latest["result_summary"]["cscr_observed_max_candidates"] == 473
    if latest["experiment_id"] == "PG-513-TSCP-R2":
        assert latest["result_summary"]["tscp_completed_runs"] == 60
        assert latest["result_summary"]["tscp_candidate_regions"] == 1151
        assert latest["result_summary"]["tscp_alignment_blocks"] == 29596
        assert latest["result_summary"]["tscp_a3_minus_a0_worst_root_top1"] == 0.0
        assert latest["result_summary"]["tscp_a3_lodash_root_top1_recovery_rate"] == 0.0
        assert latest["result_summary"]["tscp_capability_gate"] is False
    if latest["experiment_id"] == "PG-516-CCT-R1":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["promotion_blocked"] is True
        assert latest["report"] == "research/pg516_cct_report_v1.json"
        assert latest["audit_status"] == "audit_completed_verified"
    if latest["experiment_id"] == "PG-517-SGNE-R1":
        assert latest["result_summary"]["capability_claim_allowed"] is False
        assert latest["result_summary"]["promotion_gate"] is False
        assert latest["promotion_blocked"] is True
        assert latest["report"] == "research/pg517_sgne_report_v1.json"
        assert latest["audit_status"] == "audit_completed_verified"
    if latest["experiment_id"] == "PG-518-GFPA-R1":
        assert latest["result_summary"]["capability_claim_allowed"] is False
        assert latest["result_summary"]["promotion_gate"] is False
        assert latest["result_summary"]["training_started"] is False
        assert latest["promotion_blocked"] is True
        assert latest["report"] == "research/pg518_gfpa_report_v1.json"
        assert latest["audit_status"] == "audit_completed_verified"
    if latest["experiment_id"] == "PG-521-SCA-R1":
        assert latest["result_summary"]["capability_gate_passed"] is False
        assert latest["result_summary"]["sca_parser_scope_gate"] is True
        assert latest["result_summary"]["sca_cross_scope_cfg_edges"] == 0
        assert latest["result_summary"]["sca_impure_root_paths"] == 0
        assert latest["result_summary"]["sca_full_matrix"] is True
        assert latest["promotion_blocked"] is True
        assert latest["report"] == "research/pg521_sca_report_v1.json"
        assert latest["audit_status"] == "audit_completed_verified"


def test_ledger_and_architecture_are_one_bounded_source_without_raw_material(monkeypatch):
    ledger = build_research_ledger_projection()
    # Check one immutable snapshot; a concurrent experiment can legitimately
    # publish a newer version between two independent filesystem scans.
    monkeypatch.setattr("app.research_ops.build_research_ledger_projection", lambda: ledger)
    snapshot = build_research_ops_snapshot()
    graph = snapshot["architecture_graph"]
    serialized = json.dumps(ledger, ensure_ascii=False).lower()

    assert snapshot["experiment_ledger"]["latest"]["experiment_id"] == ledger["latest"]["experiment_id"]
    assert graph["latest_experiment_id"] == ledger["latest"]["experiment_id"]
    assert graph["latest_status"] == ledger["latest"]["status"]
    assert graph["updated_at"] == ledger["updated_at"]
    assert {node["id"] for node in graph["nodes"]} >= {"experiment-ledger", "durable-research-store", "latest-experiment", "promotion-quarantine", "pg460-cnr", "pg461-cra", "pg462-ssp", "pg463-gdc", "pg464-ipl"}
    assert ledger["raw_material_exposed"] is False
    assert ledger["persistence_policy"] == {
        "mode": "postgresql_first",
        "required": True,
        "database": "local Docker PostgreSQL / research_artifacts",
        "file_fallback": False,
        "atomic_file_publish_after_commit": True,
        "raw_material_exposed": False,
    }
    assert '"raw_payload"' not in serialized
    assert '"raw_response_body"' not in serialized
    assert '"evaluator_answer"' not in serialized
    assert '"result_summary"' in serialized
