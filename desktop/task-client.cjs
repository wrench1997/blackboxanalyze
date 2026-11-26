'use strict';
const { targetURLForScope } = require('./policy.cjs');
const { authorizedUrlInScope, validatePassiveWebScope } = require('./authorized-web-scope.cjs');
const PLAN_CONTRACT_VERSION='deepseek-plan-json-schema-v1';
const AUTHORIZED_PASSIVE_SCOPE_API_VERSION='authorized-passive-scope-v1';
const TASK_LANE_MODE_API_VERSION='task-lane-mode-v1';
const JOINED_EVIDENCE_BINDING_API_VERSION='joined-evidence-binding-v2';
const JOINED_ROUTE_DISPATCH_API_VERSION='joined-route-dispatch-v1';
class TaskClient {
  /**
   * @param {string} base      loopback origin, used when no pipe is supplied
   * @param {Function} fetcher fetch implementation, used when no pipe is supplied
   * @param {object} [options]
   * @param {object} [options.pipe] an AuditPipeClient. When present the service runs as a
   *   child process on a pipe and no port is opened at all.
   */
  constructor(base = 'http://127.0.0.1:8000', fetcher = (...args) => fetch(...args), options = {}) {
    this.pipe = options.pipe || null;
    // The loopback check exists to keep the service off the network. A pipe is stricter than
    // that, so it does not need the check -- but the base is still validated when there is
    // no pipe, because then it really is an HTTP origin.
    if (this.pipe) {
      this.base = base;
      this.fetcher = fetcher;
      return;
    }
    const u = new URL(base);
    if(u.protocol!=='http:' || u.hostname!=='127.0.0.1' || u.username || u.password || u.pathname!=='/' || u.search || u.hash)
      throw new Error('任务后端必须为 127.0.0.1 HTTP origin');
    this.base=u.origin;
    this.fetcher=fetcher;
  }
  async health(timeoutMs=3000, signal) {
    // Through request(), not the raw fetcher: request() is the one place that knows whether
    // the service is a port or a pipe. Calling the fetcher here meant health always probed
    // http://127.0.0.1:8000, which is closed when the pipe transport is in use -- so a healthy
    // service reported itself offline and task creation refused to run.
    let body={};
    try {
      body = await this.request('GET', '/health', undefined, timeoutMs, signal);
    } catch (error) {
      if (signal?.aborted) throw error;
      // A 503 carrying `audit_schema_unready` is not "offline": the service answered. Keep
      // the payload so the branches below can name the missing tables.
      if (error?.detail) { body = { detail: error.detail }; }
      // A 404 means something answered and did not know the route -- an older service, not
      // a dead one. Reporting it as `offline` sent the reader to check whether the process
      // was running when the real answer was "update it".
      else if (error?.status === 404) return {status: 'version_mismatch'};
      else return {status: error?.code === 'task_api_timeout' ? 'timeout' : 'offline'};
    }
    if (body?.status === 'ready') return {
      status: 'ready',
      planner_contract_status: body?.planner_contract_version === PLAN_CONTRACT_VERSION ? 'current' : 'outdated',
      authorized_scope_api_status: body?.authorized_passive_scope_api_version === AUTHORIZED_PASSIVE_SCOPE_API_VERSION ? 'current' : 'outdated',
      task_lane_mode_api_status: body?.task_lane_mode_api_version === TASK_LANE_MODE_API_VERSION ? 'current' : 'outdated',
      task_lane_schema_status: body?.task_lane_schema_status === 'current' ? 'current' : 'migration_required',
      joined_evidence_binding_api_status: body?.joined_evidence_binding_api_version === JOINED_EVIDENCE_BINDING_API_VERSION ? 'current' : 'outdated',
      joined_route_dispatch_api_status: body?.joined_route_dispatch_api_version === JOINED_ROUTE_DISPATCH_API_VERSION ? 'current' : 'outdated',
      joined_route_trace_trust_status: ['current','unconfigured','invalid'].includes(body?.joined_route_trace_trust_status)
        ? body.joined_route_trace_trust_status : 'unavailable',
      joined_attestation_verifier_status: ['current','unconfigured','invalid'].includes(body?.joined_attestation_verifier_status)
        ? body.joined_attestation_verifier_status : 'unavailable',
      deepseek_provider: ['loopback_8861','public_gateway','unconfigured'].includes(body?.deepseek_provider)
        ? body.deepseek_provider : 'loopback_8861',
      deepseek_provider_status: /^[a-z][a-z0-9_]{0,63}$/.test(body?.deepseek_provider_status||'')
        ? body.deepseek_provider_status : 'unknown',
    };
    const detail = body?.detail;
    if (detail && typeof detail === 'object' && detail.code === 'audit_schema_unready') {
      const missing = Array.isArray(detail.missing_tables)
        ? detail.missing_tables.filter(n => typeof n === 'string' && /^[a-z_]{1,64}$/.test(n)).slice(0, 8)
        : [];
      return {status: 'schema_unready', missing_tables: missing};
    }
    if (detail && typeof detail === 'object' && detail.code === 'audit_storage_unavailable')
      return {status: 'storage_unavailable'};
    return {status: 'unavailable'};
  }

  async capabilityInventory(timeoutMs=15000, signal) {
    // Through the pipe when there is one. The raw fetcher only knows the HTTP origin, which is
    // closed under the pipe transport.
    if (this.pipe) {
      let body;
      try {
        const frame = await this.pipe.request('GET', '/api/audit/capabilities', undefined, timeoutMs, signal);
        if (Number(frame.status) >= 400) throw Object.assign(new Error('capability_http'), {code:'capability_inventory_offline'});
        body = frame.body;
      } catch (error) {
        if (signal?.aborted) throw error;
        const timedOut = error?.code === 'task_api_timeout';
        const failure = new Error(timedOut
          ? '本机源码组件清单读取超时；调查与浏览器动作未受影响。'
          : '无法连接本机源码组件清单；调查与浏览器动作未受影响。');
        failure.code = timedOut ? 'capability_inventory_timeout' : 'capability_inventory_offline';
        throw failure;
      }
      return body;
    }
    let response;
    try {
      const timeout=AbortSignal.timeout(timeoutMs);
      response=await this.fetcher(this.base+'/api/audit/capabilities',{
        method:'GET',redirect:'error',signal:signal?AbortSignal.any([signal,timeout]):timeout,
        headers:{Accept:'application/json'}
      });
    } catch(error) {
      if(signal?.aborted)throw error;
      const timedOut=error?.name==='TimeoutError';
      const failure=new Error(timedOut
        ?'本机源码组件清单读取超时；调查与浏览器动作未受影响。'
        :'无法连接本机源码组件清单；调查与浏览器动作未受影响。');
      failure.code=timedOut?'capability_inventory_timeout':'capability_inventory_offline';
      throw failure;
    }
    let value;
    try { value=await response.json(); }
    catch {
      const error=new Error('本机源码组件清单返回了无效 JSON。');
      error.code='capability_inventory_invalid_json';
      throw error;
    }
    if(!response.ok){
      const error=response.status===404
        ?new Error('本机任务服务版本较旧，未提供源码组件清单。')
        :new Error(`读取本机源码组件清单失败（HTTP ${response.status}）。`);
      error.status=response.status;
      error.code=response.status===404?'capability_inventory_unavailable':'capability_inventory_http_error';
      throw error;
    }
    if(!value||typeof value!=='object'||Array.isArray(value)||
       value.schema!=='bba-website-audit-capabilities-v2'||
       !value.desktop_workbench||typeof value.desktop_workbench!=='object'||
       !value.desktop_workbench.components||typeof value.desktop_workbench.components!=='object'||
       Array.isArray(value.desktop_workbench.components)){
      const error=new Error('本机源码组件清单版本不兼容。');
      error.code='capability_inventory_contract_mismatch';
      throw error;
    }
    return value;
  }
  async request(method, route, body, timeoutMs=5000, signal) {
    // One transport switch, here, because every call goes through this method. Nothing above
    // it needs to know whether the service is a port or a pipe.
    if (this.pipe) return this._requestOverPipe(method, route, body, timeoutMs, signal);
    const timeout=AbortSignal.timeout(timeoutMs),requestSignal=signal?AbortSignal.any([signal,timeout]):timeout;
    let r;
    try{
      r=await this.fetcher(this.base+'/api/audit/tasks'+route,{method,redirect:'error',signal:requestSignal,headers:{'Content-Type':'application/json'},...(body?{body:JSON.stringify(body)}:{})});
    }catch(error){
      if(signal?.aborted)throw error;
      const timedOut=error?.name==='TimeoutError';
      const failure=new Error(timedOut
        ?`任务 API ${this.base} 响应超时；请检查本机任务服务与数据库状态后重试。`
        :`任务 API ${this.base} 当前无法连接；请启动配置的本机任务服务。应用不会切换到临时数据库。`);
      failure.code=timedOut?'task_api_timeout':'task_api_offline';
      throw failure;
    }
    const value=await r.json();
    if(!r.ok){
      if(r.status===404&&route.includes('/scope/')&&value?.detail==='Not Found'){
        const error=new Error('本机任务 API 缺少授权网站请求预算接口；调查未执行。请更新本机任务服务后重试。');
        error.status=r.status;error.code='task_api_scope_contract_outdated';throw error;
      }
      // `detail` is a string for most routes, but the health route answers with an object:
      // `{ code: 'audit_schema_unready', missing_tables: [...] }`. Reading only the string
      // form left `error.code` undefined, so `health()` fell through to `offline` and told
      // the user the service was down when it was up and reporting a schema problem.
      const detailIsObject = value && typeof value.detail === 'object' && value.detail !== null;
      const code = typeof value.detail === 'string'
          && /^[a-z][a-z0-9_]{0,95}$/.test(value.detail)
        ? value.detail
        : (detailIsObject && typeof value.detail.code === 'string'
           && /^[a-z][a-z0-9_]{0,95}$/.test(value.detail.code)
           ? value.detail.code : undefined);
      const detail=code||'请求无效';
      const error=new Error(`任务服务 HTTP ${r.status}：${detail}`);
      error.status=r.status;
      if(code)error.code=code;
      // The health route's payload is the only thing that says which tables are missing;
      // dropping it here is why the caller could not report them.
      if(detailIsObject)error.detail=value.detail;
      throw error;
    }
    return value;
  }

  /**
   * One request to an absolute service path, no task prefix.
   *
   * `request()` prepends `/api/audit/tasks` because that is what every task route needs.
   * A few routes live beside it rather than under it -- `/api/audit/capabilities` is the
   * one `bba_audit_status` calls -- and sending those through `request()` produced
   * `/api/audit/tasks/api/audit/capabilities`, a 404 that read to the model as "the
   * service is down".
   */
  async absoluteRequest(method, path, body, timeoutMs = 5000, signal) {
    if (this.pipe) return this._requestOverPipe(method, path, body, timeoutMs, signal);
    const timeout = AbortSignal.timeout(timeoutMs);
    const requestSignal = signal ? AbortSignal.any([signal, timeout]) : timeout;
    let r;
    try {
      r = await this.fetcher(this.base + path, {
        method, redirect: 'error', signal: requestSignal,
        headers: { 'Content-Type': 'application/json' },
        ...(body === undefined ? {} : { body: JSON.stringify(body) }),
      });
    } catch (error) {
      if (signal?.aborted) throw error;
      const timedOut = error?.name === 'TimeoutError';
      const failure = new Error(timedOut
        ? `任务 API ${this.base} 响应超时；请检查本机任务服务与数据库状态后重试。`
        : `任务 API ${this.base} 当前无法连接；请启动配置的本机任务服务。应用不会切换到临时数据库。`);
      failure.code = timedOut ? 'task_api_timeout' : 'task_api_offline';
      throw failure;
    }
    const value = await r.json();
    if (!r.ok) {
      const code = typeof value.detail === 'string' && /^[a-z][a-z0-9_]{0,95}$/.test(value.detail)
        ? value.detail : undefined;
      const error = new Error(`任务服务 HTTP ${r.status}：${code || '请求无效'}`);
      error.status = r.status;
      if (code) error.code = code;
      throw error;
    }
    return value;
  }

  /**
   * The same request over the pipe. Error codes match the HTTP path exactly, so a caller that
   * handles `task_api_offline` keeps working without knowing which transport ran.
   */
  async _requestOverPipe(method, route, body, timeoutMs, signal) {
    let frame;
    try {
      frame = await this.pipe.request(method, '/api/audit/tasks' + route, body, timeoutMs, signal);
    } catch (error) {
      if (signal?.aborted) throw error;
      if (error?.code === 'task_api_timeout') {
        const failure = new Error('任务 API 响应超时；请检查本机任务服务与数据库状态后重试。');
        failure.code = 'task_api_timeout';
        throw failure;
      }
      const failure = new Error('任务 API 当前无法连接；本机任务服务没有运行。应用不会切换到临时数据库。');
      failure.code = 'task_api_offline';
      throw failure;
    }
    const status = Number(frame.status) || 500;
    const value = frame.body ?? {};
    if (status >= 400) {
      if (status === 404 && route.includes('/scope/') && value?.detail === 'Not Found') {
        const error = new Error('本机任务 API 缺少授权网站请求预算接口；调查未执行。请更新本机任务服务后重试。');
        error.status = status; error.code = 'task_api_scope_contract_outdated'; throw error;
      }
      const code = typeof value.detail === 'string' && /^[a-z][a-z0-9_]{0,95}$/.test(value.detail)
        ? value.detail : undefined;
      const detail = code || '请求无效';
      const error = new Error(`任务服务 HTTP ${status}：${detail}`);
      error.status = status;
      if (code) error.code = code;
      throw error;
    }
    return value;
  }
  id(id) {if(typeof id!=='string'||!/^[0-9a-f-]{36}$/i.test(id))throw new Error('无效 task ID');return '/'+id;}
  list(offset=0){if(!Number.isSafeInteger(offset)||offset<0)throw new Error('无效分页');return this.request('GET','?limit=50&offset='+offset);}
  async create(url,scopeContract=null,laneMode='website_only'){
    if(!['source_only','website_only','joined'].includes(laneMode))throw new Error('无效任务 lane');
    if(laneMode==='source_only'){
      if(url!==null||scopeContract!==null)throw new Error('仅源码任务不能携带网站 URL 或范围');
    }else if(typeof url!=='string')throw new Error('网站任务必须提供目标 URL');
    let scope=null,normalizedUrl=null;
    if(laneMode!=='source_only'){
      if(scopeContract!==null){
        scope=validatePassiveWebScope(scopeContract);
        if(!authorizedUrlInScope(url,scope))throw new Error('任务 URL 不在明确授权的被动范围内');
      }
      normalizedUrl=targetURLForScope(url,scope).origin+'/';
    }
    const health=await this.health();
    if(health.status!=='ready'){
      const error=new Error(`任务未创建：本机任务 API 状态为 ${health.status}`);
      error.code='task_api_unready';throw error;
    }
    if(scope&&health.authorized_scope_api_status!=='current'){
      const error=new Error('本机任务 API 版本过旧，不支持授权网站预算与范围合同；调查未创建，请更新本机任务服务后重试。');
      error.code='task_api_scope_contract_outdated';throw error;
    }
    if(health.task_lane_mode_api_status!=='current'){
      const error=new Error('本机任务 API 不支持 source_only / website_only / joined lane 合同；任务未创建，请更新本机任务服务。');
      error.code='task_lane_mode_contract_outdated';throw error;
    }
    if(health.task_lane_schema_status!=='current'){
      const error=new Error('任务数据库需要手动应用 Alembic 004 才能创建 lane 任务；未自动修改数据库。');
      error.code='task_lane_migration_required';throw error;
    }
    if(laneMode==='joined'&&health.joined_evidence_binding_api_status!=='current'){
      const error=new Error('本机任务 API 不支持 joined 构建/部署绑定合同；未创建关联任务，请更新任务服务。');
      error.code='joined_binding_contract_outdated';throw error;
    }
    const body={max_actions:40,mode:'website_frontend_only',lane_mode:laneMode};
    if(normalizedUrl!==null)body.target_url=normalizedUrl;
    if(scope!==null)body.scope_contract=scope;
    return this.request('POST','',body);
  }
  createSourceOnly(){return this.create(null,null,'source_only');}
  async recordJoinedBuildDeploymentAttestation(id,attestation){
    const taskId=this.id(id).slice(1);
    if(!attestation||typeof attestation!=='object'||Array.isArray(attestation)||attestation.task_id!==taskId)
      throw new Error('构建/部署证明与当前任务不匹配');
    const health=await this.health();
    if(health.status!=='ready'||health.joined_evidence_binding_api_status!=='current'){
      const error=new Error('本机任务 API 不支持 joined 构建/部署绑定合同；证明未提交。');
      error.code='joined_binding_contract_outdated';throw error;
    }
    return this.request('POST',this.id(id)+'/joined-build-deployment-attestation',{attestation},15000);
  }
  async recordJoinedRouteDispatchAttestation(id,attestation){
    const taskId=this.id(id).slice(1);
    if(!attestation||typeof attestation!=='object'||Array.isArray(attestation)||attestation.task_id!==taskId)
      throw new Error('route dispatch 证明与当前任务不匹配');
    const health=await this.health();
    if(health.status!=='ready'||health.joined_route_dispatch_api_status!=='current'){
      const error=new Error('本机任务 API 不支持 joined route dispatch 合同；证明未提交。');
      error.code='joined_route_dispatch_contract_outdated';throw error;
    }
    if(health.joined_route_trace_trust_status!=='current'){
      const error=new Error('本机任务 API 的独立 runtime-trace 信任根未就绪；证明未提交。');
      error.code=health.joined_route_trace_trust_status==='unconfigured'
        ?'joined_route_dispatch_trust_unconfigured':'joined_route_dispatch_trust_unavailable';
      throw error;
    }
    return this.request('POST',this.id(id)+'/joined-route-dispatch-attestation',{attestation},15000);
  }
  get(id){return this.request('GET',this.id(id));}
  // Session import is read-only against a credential store, so the listing is a
  // plain GET and the import needs a longer timeout (cookie decryption).
  sessionProfiles(){return this.request('GET','/session/profiles',undefined,15000);}
  async importTaskSession(id,body){
    if(!body||typeof body!=='object'||Array.isArray(body))throw new Error('无效会话导入请求');
    const mode=body.mode;
    if(!['in_app_login','cookie_jar','browser_profile'].includes(mode))throw new Error('无效会话导入模式');
    if('origin' in body||'target_origin' in body)
      throw new Error('会话导入不接受调用方指定 origin；origin 属于任务本身');
    if(mode!=='in_app_login'&&body.consent!==true)
      throw new Error('导入登录态需要显式确认');
    return this.request('POST',this.id(id)+'/session/import',body,20000);
  }
  events(id,after=0,timeoutMs=5000){if(!Number.isSafeInteger(after)||after<0)throw new Error('无效事件游标');return this.request('GET',this.id(id)+'/events?after='+after,undefined,timeoutMs);}
  scopeBudget(id,scopeId){
    if(typeof scopeId!=='string'||!/^[0-9a-f-]{36}$/i.test(scopeId))throw new Error('无效 scope ID');
    return this.request('GET',this.id(id)+'/scope/budget?scope_id='+encodeURIComponent(scopeId));
  }
  consumeScopeRequest(id,scopeId,requestId){
    for(const value of [scopeId,requestId])
      if(typeof value!=='string'||!/^[0-9a-f-]{36}$/i.test(value))throw new Error('无效 scope request receipt');
    return this.request('POST',this.id(id)+'/scope/consume',{scope_id:scopeId,request_id:requestId});
  }
  scopeNavigationBudget(id,scopeId){
    if(typeof scopeId!=='string'||!/^[0-9a-f-]{36}$/i.test(scopeId))throw new Error('无效 scope ID');
    return this.request('GET',this.id(id)+'/scope/navigation-budget?scope_id='+encodeURIComponent(scopeId));
  }
  consumeScopeNavigation(id,scopeId,requestId){
    for(const value of [scopeId,requestId])
      if(typeof value!=='string'||!/^[0-9a-f-]{36}$/i.test(value))throw new Error('无效 scope navigation receipt');
    return this.request('POST',this.id(id)+'/scope/navigation-consume',{scope_id:scopeId,request_id:requestId});
  }
  reconcileInterrupted(id,expectedRevision){
    if(!Number.isSafeInteger(expectedRevision)||expectedRevision<1)throw new Error('无效恢复版本');
    return this.request('POST',this.id(id)+'/recover-interrupted',
      {expected_revision:expectedRevision},15000);
  }
  async streamEvents(id,after,signal,onEvent,onOpen=()=>{}) {
    if(!Number.isSafeInteger(after)||after<0)throw new Error('无效事件游标');
    if(typeof onEvent!=='function')throw new Error('事件回调无效');
    const route=this.id(id)+'/events/stream?after='+after;
    const response=await this.fetcher(this.base+'/api/audit/tasks'+route,{
      method:'GET',redirect:'error',signal,headers:{Accept:'text/event-stream','Cache-Control':'no-cache'}
    });
    if(!response.ok||!response.body){const error=new Error(`任务事件流 HTTP ${response.status}`);error.status=response.status;throw error;}
    onOpen();
    const reader=response.body.getReader(),decoder=new TextDecoder();
    let buffer='',fields={data:[]},lastEventId=String(after),finished=false,frameBytes=0;
    const dispatch=async()=>{
      if(!fields.data.length){fields={data:[]};frameBytes=0;return false;}
      const packet={id:fields.id===undefined?lastEventId:fields.id,event:fields.event||'message',data:fields.data.join('\n')};
      if(fields.id!==undefined)lastEventId=fields.id;
      fields={data:[]};frameBytes=0;
      return (await onEvent(packet))===true;
    };
    const line=async value=>{
      const current=value.endsWith('\r')?value.slice(0,-1):value;
      if(current==='')return dispatch();
      frameBytes+=Buffer.byteLength(current,'utf8')+1;
      if(frameBytes>1048576)throw new Error('任务事件帧超过容量限制');
      if(current.startsWith(':'))return false;
      const separator=current.indexOf(':');
      const name=separator<0?current:current.slice(0,separator);
      let content=separator<0?'':current.slice(separator+1);
      if(content.startsWith(' '))content=content.slice(1);
      if(name==='data')fields.data.push(content);
      else if(name==='event')fields.event=content;
      else if(name==='id'&&!content.includes('\0'))fields.id=content;
      // retry is a server hint; the desktop owns bounded reconnect policy.
      return false;
    };
    try {
      while(!finished){
        const {value,done}=await reader.read();
        buffer+=done?decoder.decode():decoder.decode(value,{stream:true});
        if(Buffer.byteLength(buffer,'utf8')>1048576)throw new Error('任务事件流超过容量限制');
        let newline;
        while((newline=buffer.indexOf('\n'))>=0){
          const next=buffer.slice(0,newline);buffer=buffer.slice(newline+1);
          if(await line(next)){finished=true;break;}
        }
        if(done){if(buffer.length&&await line(buffer))finished=true;buffer='';if(!finished)await dispatch();break;}
      }
    } finally { await reader.cancel().catch(()=>{});reader.releaseLock(); }
  }
  report(id){return this.request('GET',this.id(id)+'/report');}
  // File a task under a workspace folder. Separate from create() because the workspace is a
  // filing decision made after the task exists, not a property of what the task may touch.
  attachWorkspace(id,workspaceId){return this.request('POST',this.id(id)+'/workspace',{workspace_id:workspaceId});}
  analyzeBrowserSource(id,capture){return this.request('POST',this.id(id)+'/source-analysis',capture,30000);}
  analyzeRepositorySource(id,selection){return this.request('POST',this.id(id)+'/repository-source-analysis',selection,45000);}
  analyzeRepositoryDependencies(id,selection){return this.request('POST',this.id(id)+'/repository-dependency-analysis',selection,45000);}
  runBrowserModelB(id,capture){return this.request('POST',this.id(id)+'/source-model-b',capture,140000);}
  deepseekChat(id,turn,{signal}={}){
    if(!turn||typeof turn.turn_id!=='string'||!/^[0-9a-f-]{36}$/i.test(turn.turn_id)||
       !Array.isArray(turn.messages)||turn.messages.length<1||turn.messages.length>16)
      throw new Error('无效 DeepSeek 任务对话');
    return this.request('POST',this.id(id)+'/deepseek-chat',turn,100000,signal);
  }
  deepseekPlan(id,turn,{signal}={}){
    if(!turn||typeof turn.turn_id!=='string'||!/^[0-9a-f-]{36}$/i.test(turn.turn_id)||
       !Array.isArray(turn.messages)||turn.messages.length<1||turn.messages.length>16)
      throw new Error('无效 DeepSeek 任务计划');
    return this.health(3000,signal).then(health=>{
      if(health.status==='ready'&&health.planner_contract_status!=='current'){
        const error=new Error('任务服务已连接，但 DeepSeek 计划器版本过旧或未知；请更新并重启本机任务 API 后再继续 Agent 工具。');
        error.code='task_plan_contract_mismatch';
        throw error;
      }
      return this.request('POST',this.id(id)+'/deepseek-plan',turn,100000,signal);
    });
  }
  recordAgentToolResult(id,receipt){
    if(!receipt||typeof receipt.turn_id!=='string'||!/^[0-9a-f-]{36}$/i.test(receipt.turn_id)||
       !['completed','failed'].includes(receipt.status)||
       !['analyze_current_page','inspect_http_history','navigate_safe_link','query_source_candidates','run_authorized_preflight'].includes(receipt.tool_name)||
       (receipt.status==='completed'&&['analyze_current_page','run_authorized_preflight'].includes(receipt.tool_name)&&
         !(typeof receipt.capture_id==='string'&&/^[0-9a-f-]{36}$/i.test(receipt.capture_id)))||
       (receipt.status==='completed'&&receipt.tool_name==='inspect_http_history'&&receipt.capture_id!==undefined)||
       (receipt.tool_name==='navigate_safe_link'&&
         !(typeof receipt.source_capture_id==='string'&&/^[0-9a-f-]{36}$/i.test(receipt.source_capture_id)&&
           typeof receipt.link_id==='string'&&/^link_[1-9][0-9]{0,3}$/.test(receipt.link_id)) )||
       (receipt.status==='completed'&&receipt.tool_name==='navigate_safe_link'&&
         !(typeof receipt.capture_id==='string'&&/^[0-9a-f-]{36}$/i.test(receipt.capture_id)))||
       (receipt.tool_name==='query_source_candidates'&&
         !(typeof receipt.selection_sha256==='string'&&/^[0-9a-f]{64}$/.test(receipt.selection_sha256)&&
           Number.isSafeInteger(receipt.offset)&&receipt.offset>=32&&receipt.offset<=192&&receipt.offset%8===0&&
           receipt.limit===8&&receipt.capture_id===undefined&&receipt.source_capture_id===undefined&&receipt.link_id===undefined))||
       (receipt.tool_name!=='query_source_candidates'&&
         (receipt.selection_sha256!==undefined||receipt.offset!==undefined||receipt.limit!==undefined))||
       (receipt.status==='failed'&&(receipt.capture_id!==undefined||!(typeof receipt.failure_class==='string'))))
      throw new Error('无效 Agent 工具回执');
    return this.request('POST',this.id(id)+'/deepseek-tool-result',receipt,30000);
  }
  claimVisibleBrowserExecution(taskId,actionId,commandId){
    const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
    if(!uuid.test(actionId||'')||!uuid.test(commandId||''))throw new Error('无效可见浏览器执行命令');
    return this.request('POST',this.id(taskId)+'/browser-executions/'+actionId+'/claim',
      {command_id:commandId},10000);
  }
  completeVisibleBrowserExecution(taskId,actionId,result){
    const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
    const failures=new Set(['browser_unavailable','task_state_changed','target_mismatch',
      'page_precondition_failed','source_hash_mismatch','unsupported_command',
      'browser_result_timeout','browser_execution_unknown']);
    if(!uuid.test(actionId||'')||!result||typeof result!=='object'||Array.isArray(result)||
       !uuid.test(result.command_id||'')||typeof result.command_token!=='string'||
       !/^[0-9a-f]{64}$/i.test(result.command_token)||
       !['completed','not_started','outcome_unknown'].includes(result.status))
      throw new Error('无效可见浏览器执行回执');
    const keys=Object.keys(result).sort().join(',');
    if(result.status==='completed'){
      if(keys!=='command_id,command_token,observation,status'||!result.observation||
         typeof result.observation!=='object'||Array.isArray(result.observation))
        throw new Error('无效可见浏览器观测回执');
    }else if(keys!=='command_id,command_token,failure_class,status'||!failures.has(result.failure_class)){
      throw new Error('无效可见浏览器失败回执');
    }
    return this.request('POST',this.id(taskId)+'/browser-executions/'+actionId+'/result',result,15000);
  }
  claimVisibleBrowserHttpExecution(taskId,actionId,commandId){
    const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
    if(!uuid.test(actionId||'')||!uuid.test(commandId||''))throw new Error('无效可见浏览器 HTTP 命令');
    return this.request('POST',this.id(taskId)+'/browser-http-executions/'+actionId+'/claim',
      {command_id:commandId},10000);
  }
  completeVisibleBrowserHttpExecution(taskId,actionId,result){
    const uuid=/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;
    const hash=/^[0-9a-f]{64}$/i;
    const failures=new Set(['browser_unavailable','task_state_changed','target_mismatch','browser_session_mismatch',
      'page_precondition_failed','unsupported_command','request_body_limit',
      'response_limit_exceeded','browser_redirect_rejected','browser_result_timeout',
      'browser_execution_unknown']);
    if(!uuid.test(actionId||'')||!result||typeof result!=='object'||Array.isArray(result)||
       !uuid.test(result.command_id||'')||typeof result.command_token!=='string'||
       !hash.test(result.command_token)||!['completed','not_started','outcome_unknown'].includes(result.status))
      throw new Error('无效可见浏览器 HTTP 回执');
    const keys=Object.keys(result).sort().join(',');
    if(result.status==='completed'){
      if(keys!=='command_id,command_token,response,status'||!result.response||
         typeof result.response!=='object'||Array.isArray(result.response)||
         Object.keys(result.response).sort().join(',')!==
          'body_b64,body_sha256,final_url,headers,redirected,request_sha256,status_code'||
         typeof result.response.body_b64!=='string'||result.response.body_b64.length>87384||
         !hash.test(result.response.body_sha256||'')||!hash.test(result.response.request_sha256||''))
        throw new Error('无效可见浏览器 HTTP 响应回执');
    }else if(keys!=='command_id,command_token,failure_class,status'||!failures.has(result.failure_class)){
      throw new Error('无效可见浏览器 HTTP 失败回执');
    }
    return this.request('POST',this.id(taskId)+'/browser-http-executions/'+actionId+'/result',result,20000);
  }
  targetGraph(id){return this.request('GET',this.id(id)+'/target-graph');}
  recordBrowserObservations(id,batch){
    if(!batch||typeof batch.batch_id!=='string'||!/^[0-9a-f-]{36}$/i.test(batch.batch_id)||
       !Array.isArray(batch.observations)||batch.observations.length<1||batch.observations.length>100)
      throw new Error('无效浏览器观测批次');
    return this.request('POST',this.id(id)+'/observations',batch);
  }
  recordBrowserActions(id,batch){
    if(!batch||typeof batch.batch_id!=='string'||!/^[0-9a-f-]{36}$/i.test(batch.batch_id)||
       !Array.isArray(batch.records)||batch.records.length<1||batch.records.length>100)
      throw new Error('无效 Chromium 页面交互批次');
    return this.request('POST',this.id(id)+'/browser-actions',batch);
  }
  recordBrowserDialogs(id,batch){
    const uuid=value=>typeof value==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value);
    const dialogTypes=new Set(['alert','confirm','prompt','beforeunload']);
    const frameRelations=new Set(['main_frame','other_frame']);
    const messageBuckets=new Set(['empty','short','medium','long','unavailable']);
    const dispositions=new Set(['dismissed','dismiss_failed','left_open_for_user']);
    if(!batch||!uuid(batch.batch_id)||!Array.isArray(batch.records)||batch.records.length<1||batch.records.length>100||
       batch.records.some(row=>{
         if(!row||typeof row!=='object'||Array.isArray(row))return true;
         const keys=Object.keys(row).sort().join(','),base=['dialog_id','dialog_type','frame_relation',
           'message_length_bucket','disposition'];
         if(![base.sort().join(','),[...base,'page_capture_id'].sort().join(',')].includes(keys))return true;
         return !uuid(row.dialog_id)||!dialogTypes.has(row.dialog_type)||!frameRelations.has(row.frame_relation)||
           !messageBuckets.has(row.message_length_bucket)||!dispositions.has(row.disposition)||
           ('page_capture_id' in row&&!uuid(row.page_capture_id));
       }))throw new Error('无效 JavaScript 弹窗观察批次');
    return this.request('POST',this.id(id)+'/browser-dialogs',batch);
  }
  resolveBrowserDialog(id,dialogId,resolution){
    const uuid=value=>typeof value==='string'&&/^[0-9a-f]{8}-[0-9a-f]{4}-[1-8][0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/i.test(value);
    if(!uuid(dialogId)||!resolution||typeof resolution!=='object'||Array.isArray(resolution)||
       Object.keys(resolution).join(',')!=='disposition'||
       !new Set(['dismissed','dismiss_failed']).has(resolution.disposition))
      throw new Error('无效 JavaScript 弹窗处理回执');
    return this.request('POST',this.id(id)+'/browser-dialogs/'+dialogId+'/resolution',resolution);
  }
  recordBrowserResponsePageBindings(id,batch){
    if(!batch||typeof batch.batch_id!=='string'||!/^[0-9a-f-]{36}$/i.test(batch.batch_id)||
       !Array.isArray(batch.bindings)||batch.bindings.length<1||batch.bindings.length>100||
       batch.bindings.some(row=>{
         if(!row||typeof row.observation_id!=='string'||!/^[0-9a-f-]{36}$/i.test(row.observation_id)||
            typeof row.response_page_capture_id!=='string'||!/^[0-9a-f-]{36}$/i.test(row.response_page_capture_id))return true;
         const keys=Object.keys(row).sort().join(','),base=['observation_id','response_page_capture_id'];
         const allowed=[base.join(','),[...base,'form_submission_state'].sort().join(','),
           [...base,'form_submission_action_id','form_submission_state','request_page_capture_id'].sort().join(',')];
         if(!allowed.includes(keys))return true;
         if(row.form_submission_state===undefined)
           return row.form_submission_action_id!==undefined||row.request_page_capture_id!==undefined;
         if(!['matched_unique','ambiguous','not_observed'].includes(row.form_submission_state))return true;
         if(row.form_submission_state==='matched_unique')
           return typeof row.form_submission_action_id!=='string'||!/^[0-9a-f-]{36}$/i.test(row.form_submission_action_id)||
             typeof row.request_page_capture_id!=='string'||!/^[0-9a-f-]{36}$/i.test(row.request_page_capture_id);
         return row.form_submission_action_id!==undefined||row.request_page_capture_id!==undefined;
       }))
      throw new Error('无效浏览器响应页绑定批次');
    return this.request('POST',this.id(id)+'/response-page-bindings',batch);
  }
  recordBrowserInterceptions(id,batch){
    if(!batch||typeof batch.batch_id!=='string'||!/^[0-9a-f-]{36}$/i.test(batch.batch_id)||
       typeof batch.origin!=='string'||!Array.isArray(batch.records)||batch.records.length<1||batch.records.length>100)
      throw new Error('无效浏览器拦截批次');
    return this.request('POST',this.id(id)+'/interceptions',batch);
  }
  control(id,operation,revision,options={}){
    if(!['start','pause','resume','cancel'].includes(operation)||!Number.isSafeInteger(revision)||revision<1||
       !options||typeof options!=='object'||Array.isArray(options)||
       Object.keys(options).some(key=>key!=='visible_capture')||
       (options.visible_capture!==undefined&&operation!=='start'))throw new Error('无效任务控制');
    return this.request('POST',this.id(id)+'/'+operation,{expected_revision:revision,
      ...(options.visible_capture===undefined?{}:{visible_capture:options.visible_capture})});
  }
}
module.exports={TaskClient,PLAN_CONTRACT_VERSION,AUTHORIZED_PASSIVE_SCOPE_API_VERSION,
  TASK_LANE_MODE_API_VERSION,JOINED_EVIDENCE_BINDING_API_VERSION,JOINED_ROUTE_DISPATCH_API_VERSION};
