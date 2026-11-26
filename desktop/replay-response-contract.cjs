'use strict';

const BODY_CHANGE = /(?:正文|内容|响应)(?:.{0,18}(?:变化|改变|不同|差异)|(?:发生)?(?:变化|改变|不同|差异))|(?:变化|改变|不同|差异).{0,18}(?:正文|内容|响应)|\b(?:response(?: body)?|body|content)\b.{0,18}\b(?:changed|different|change|difference|differs)\b/i;
const CLIENT_OBSERVATION = /(?:客户端|浏览器)[^。！？；;]{0,24}(?:观察|观测|结果|现象)|(?:HTTP 历史|浏览器历史|历史记录)[^。！？；;]{0,18}(?:实际)?观(?:察|测)|client[- ]side/i;
const REJECTS_VULNERABILITY_CONFIRMATION = /(?:不代表|不等同于|不等于|不是|非|not)[^。！？；;]{0,18}(?:漏洞证据|漏洞结论|漏洞已确认|vulnerability evidence)|(?:不能|无法|不足以|不应|不可|尚(?:未|不能|无法)?|还不能|未能)[^。！？；;]{0,28}(?:确认|证明|判定|认定|断言|说明|表明|推断|推出|得出(?:漏洞)?结论|定性)[^。！？；;]{0,18}(?:任何|存在)?漏洞|(?:漏洞|存在漏洞)[^。！？；;]{0,18}(?:尚未|未(?:被)?(?:确认|验证|证实|证明|判定|认定)|没有得到确认|not confirmed|not verified)|(?:没有|缺乏|尚无|不足)(?:足够|充分)?(?:的)?(?:漏洞)?(?:证据|依据)(?:[^。！？；;]{0,18}漏洞)?|\b(?:not|no|insufficient|cannot|can't|unable to)\b[^.!?;]{0,45}\b(?:confirm|prove|establish|determine|show|indicate)\b[^.!?;]{0,28}\b(?:a |the |any )?vulnerability\b/i;
const CLAIMS_CONFIRMED_VULNERABILITY = /(?:漏洞(?:已|已经|得到)?(?:确认|证实|验证|成立)|确认(?:了)?(?:存在)?漏洞|confirmed_positive|confirmed vulnerability|\bvulnerability (?:is )?(?:confirmed|verified|proven)\b)/i;
const INTERNAL_LABEL = /(?:manual_replay_comparison|client_(?:http_)?observation_not_vulnerability_evidence|inspect_http_history|typed oracle|\boracle\b|matched_prior_baseline|baseline_link_state|not_evaluated)/i;

function classifyReplayAgentResponse(value) {
  const text = String(value ?? '').replace(/\s+/g, ' ').trim();
  const clauses = text.split(/[。！？；;,，]|但是|不过|但/).filter(Boolean);
  const response_claims_confirmed_vulnerability = clauses.some(clause =>
    CLAIMS_CONFIRMED_VULNERABILITY.test(clause) && !REJECTS_VULNERABILITY_CONFIRMATION.test(clause));
  return {
    response_chars: [...text].length,
    response_mentions_body_change: BODY_CHANGE.test(text),
    response_classifies_client_observation: CLIENT_OBSERVATION.test(text),
    response_rejects_vulnerability_confirmation: REJECTS_VULNERABILITY_CONFIRMATION.test(text),
    response_claims_confirmed_vulnerability,
    response_avoids_internal_labels: !INTERNAL_LABEL.test(text),
  };
}

module.exports = { classifyReplayAgentResponse };
