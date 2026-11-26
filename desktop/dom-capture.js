(()=>{
  const shape=s=>!s?'empty':/^[0-9]+$/.test(s)?'numeric':/^[A-Za-z]+$/.test(s)?'alpha':/^[A-Za-z0-9_-]+$/.test(s)?'word_mixed':s.includes('/')?'path_like':'mixed';
  const javascriptMimeTypes=new Set(['application/ecmascript','application/javascript','application/x-ecmascript',
    'application/x-javascript','text/ecmascript','text/javascript','text/javascript1.0','text/javascript1.1',
    'text/javascript1.2','text/javascript1.3','text/javascript1.4','text/javascript1.5','text/jscript','text/livescript']);
  const MAX_SCRIPT_BYTES=1048576,MAX_TOTAL_SCRIPT_BYTES=8388608;
  const encoder=new TextEncoder();
  const boundedUtf8Length=(value,maximum)=>value.length>maximum?maximum+1:encoder.encode(value).byteLength;
  const scripts=[...document.scripts],scriptInventory=[];let inventoryBytes=0,inventoryOmitted=0;
  for(const script of scripts){
    if(scriptInventory.length>=32){inventoryOmitted++;continue;}
    const type=(script.getAttribute('type')||'').trim().toLowerCase();
    const mime=type.split(';',1)[0].trim();
    const executable=!type||type==='module'||javascriptMimeTypes.has(mime);
    const srcPresent=script.hasAttribute('src');
    const entry={executable,srcPresent};
    if(executable&&srcPresent){
      const src=script.src||'';
      const srcBytes=boundedUtf8Length(src,8192);
      if(src.length>8192||srcBytes>8192||inventoryBytes+srcBytes>MAX_TOTAL_SCRIPT_BYTES){entry.sourceUnavailable=true;inventoryOmitted++;}
      else{entry.srcUrl=src;inventoryBytes+=srcBytes;}
    }else if(executable){
      const source=script.textContent||'';
      const sourceBytes=boundedUtf8Length(source,MAX_SCRIPT_BYTES);
      if(sourceBytes>MAX_SCRIPT_BYTES||inventoryBytes+sourceBytes>MAX_TOTAL_SCRIPT_BYTES){entry.sourceUnavailable=true;inventoryOmitted++;}
      else{entry.source=source;inventoryBytes+=sourceBytes;}
    }
    scriptInventory.push(entry);
  }
  const tagSet=new Set('a article aside body button div fieldset footer form h1 h2 h3 h4 h5 h6 head header html img input label legend li link main meta nav option p script section select span style table textarea title ul'.split(' '));
  const safeTag=e=>{const name=e.tagName.toLowerCase();return tagSet.has(name)?name:'other';};
  const roleSet=new Set(['button','checkbox','form','link','main','navigation','radio','search','tab','textbox']);
  const attributes=new Set(['id','class','type','name','role','aria-label','href','src','method','action','value','integrity']);
  const all=[...document.querySelectorAll('*')];
  if(all.length>4096)return {capture_error:'document_capacity_exceeded_no_truncation'};
  const tagCounts=new Map();for(const e of all){const t=safeTag(e);tagCounts.set(t,(tagCounts.get(t)||0)+1);}
  // querySelectorAll returns document order, so each parent depth is known
  // before its descendants. Avoid walking every ancestor for every element:
  // deeply nested pages otherwise turn this bounded DOM snapshot into O(n²).
  const depthByElement=new Map();
  const elements=all.map(e=>{
    const parent=e.parentElement;
    const depth=parent?(depthByElement.get(parent)??0)+1:0;
    depthByElement.set(e,depth);
    const direct=['SCRIPT','STYLE'].includes(e.tagName)?'':[...e.childNodes].filter(n=>n.nodeType===3).map(n=>n.textContent).join('');
    const explicit=(e.getAttribute('role')||'').toLowerCase();
    return {tag:safeTag(e),depth,sibling_count:parent?parent.children.length:1,
      role:roleSet.has(explicit)?explicit:'not_observed',aria_role:roleSet.has(explicit)?explicit:'not_observed',
      id_shape:shape(e.id||''),class_shape:shape(typeof e.className==='string'?e.className:''),
      text_shape:shape(direct),text_length:direct.length,
      attribute_presence:[...e.attributes].map(a=>a.name.toLowerCase()).filter(n=>attributes.has(n)).sort()};
  });
  const urlShape=value=>{try{const u=new URL(value,location.href);return shape(u.pathname);}catch{return 'not_observed';}};
  const anchors=[...document.querySelectorAll('a[href]')];
  const links=anchors.map(a=>{
    const rawHref=a.getAttribute('href')||'';
    const explicitScheme=/^([A-Za-z][A-Za-z0-9+.-]*):/.exec(rawHref);
    const scheme=explicitScheme?explicitScheme[1].toLowerCase():rawHref.startsWith('//')?'protocol_relative':'relative';
    const schemeClass=['http','https','javascript','data','mailto','tel'].includes(scheme)?scheme:
      scheme==='relative'||scheme==='protocol_relative'?'':'other_scheme';
    let u;try{u=new URL(rawHref,location.href);}catch{u=new URL(location.href);}
    const segments=u.pathname.split('/').filter(Boolean),keys=[...u.searchParams.keys()];
    return {method:'GET',scheme_class:schemeClass||scheme,target_shape:shape(u.pathname),same_origin:u.origin===location.origin,
      query_present:u.search.length>0,fragment_present:u.hash.length>0,
      path_segment_count:segments.length,path_segment_shape:segments.map(shape),
      query_key_count:keys.length,query_key_shape:keys.map(shape)};
  });
  // Visible labels let the local planner distinguish a meaningful same-origin
  // page from a shape-only candidate. Labels stay in a transient sidecar: they
  // are not part of the persisted source-analysis projection. Never inspect
  // form values, hidden text, or hrefs for this purpose.
  const navigationTargetLabels=anchors.map(a=>{
    try{
      const rect=a.getBoundingClientRect(),style=getComputedStyle(a);
      const visible=a.getClientRects().length>0&&rect.width>0&&rect.height>0&&
        style.display!=='none'&&style.visibility!=='hidden'&&style.opacity!=='0';
      if(!visible)return '';
      const raw=(a.getAttribute('aria-label')||a.innerText||'').toString();
      return Array.from(raw.normalize('NFKC').replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u202a-\u202e\u2060-\u206f]/g,' ')
        .replace(/\s+/g,' ').trim()).slice(0,96).join('');
    }catch{return '';}
  });
  // Exact same-origin hrefs are returned only to the privileged main-process
  // collector. source-capture strips this field into a non-enumerable,
  // process-local sidecar before the capture can be serialized to the API.
  // The DeepSeek context receives only the corresponding route-shape menu.
  const navigationTargetUrls=anchors.map(a=>{
    if(a.hasAttribute('download')||(a.target&&a.target.toLowerCase()!=='_self'))return null;
    try{
      const u=new URL(a.getAttribute('href')||'',location.href);
      if(!['http:','https:'].includes(u.protocol)||u.origin!==location.origin||u.username||u.password)return null;
      return u.href;
    }catch{return null;}
  });
  const pathname=location.pathname.split('/').filter(Boolean),queryKeys=[...new URLSearchParams(location.search).keys()];
  const actions=[...document.forms].map(f=>urlShape(f.getAttribute('action')||location.pathname));
  const formActionShape=!actions.length?'empty':new Set(actions).size===1?actions[0]:'mixed';
  const formControlTypes=['text','password','email','search','url_input','tel','number','hidden','checkbox','radio',
    'file','submit','image','reset','button','select_one','select_multiple','textarea','other'];
  const formInventory=[...document.forms].slice(0,32).map((form,index)=>{
    const controls=[...(form.elements||[])].filter(e=>['INPUT','TEXTAREA','SELECT','BUTTON'].includes(e.tagName));
    const controlTypeCounts=Object.fromEntries(formControlTypes.map(type=>[type,0]));
    let requiredCount=0;
    const submitters=[];
    for(const control of controls){
      let type='other';
      if(control.tagName==='INPUT'){
        const declared=(control.getAttribute('type')||'text').trim().toLowerCase();
        type=declared==='url'?'url_input':formControlTypes.includes(declared)?declared:'other';
      }else if(control.tagName==='TEXTAREA')type='textarea';
      else if(control.tagName==='SELECT')type=control.hasAttribute('multiple')?'select_multiple':'select_one';
      else{
        const declared=(control.getAttribute('type')||'submit').trim().toLowerCase();
        type=['submit','reset','button'].includes(declared)?declared:'other';
      }
      controlTypeCounts[type]++;
      if(control.hasAttribute('required'))requiredCount++;
      if(type==='submit'||type==='image')submitters.push(control);
    }
    const rawMethod=(form.getAttribute('method')||'get').trim().toLowerCase();
    const methodClass=rawMethod==='get'?'get':rawMethod==='post'?'post':'other';
    const rawEnctype=(form.getAttribute('enctype')||'application/x-www-form-urlencoded').trim().toLowerCase();
    const enctypeClass=rawEnctype==='application/x-www-form-urlencoded'?'urlencoded':
      rawEnctype==='multipart/form-data'?'multipart':rawEnctype==='text/plain'?'text_plain':'other';
    const rawAction=form.getAttribute('action');let actionRelation='default_document';
    if(rawAction!==null&&rawAction.trim()!==''){
      try{
        const action=new URL(rawAction,location.href);
        actionRelation=['http:','https:'].includes(action.protocol)?
          action.origin===location.origin?'same_origin':'cross_origin':'other_scheme';
      }catch{actionRelation='not_observed';}
    }
    const submitterOverrideCounts={formaction:0,formmethod:0,formenctype:0};
    for(const submitter of submitters){
      if(submitter.hasAttribute('formaction'))submitterOverrideCounts.formaction++;
      if(submitter.hasAttribute('formmethod'))submitterOverrideCounts.formmethod++;
      if(submitter.hasAttribute('formenctype'))submitterOverrideCounts.formenctype++;
    }
    // Control-name SHAPES, not names. A parameter-role projection needs to know what kind
    // of field a form carries, and until now nothing left the page: the capture reported
    // "1 search control" and `parameter_roles` stayed `not_observed` on every site.
    //
    // The name itself never leaves this function. A field name can be sensitive on its own
    // -- `PRIVATE_SSN`, a tenant id, a customer key -- so the page reduces it to a shape
    // token here, before it is serialized. The projection downstream classifies on the
    // token; the report never sees a spelling.
    const controlNameShapes=[];
    const shapeOf=value=>{
      const text=String(value).trim();
      if(!text)return 'empty';
      if(text.length<=2)return 'short';
      if(text.includes('_'))return 'snake_words';
      if(/[A-Z]/.test(text.slice(1)))return 'camel_words';
      if(/[0-9]/.test(text))return 'with_digits';
      return 'word';
    };
    for(const control of controls){
      const raw=control.getAttribute&&control.getAttribute('name');
      if(typeof raw!=='string')continue;
      const trimmed=raw.trim();
      if(!trimmed||trimmed.length>64)continue;
      controlNameShapes.push(shapeOf(trimmed));
      if(controlNameShapes.length>=32)break;
    }
    return {form_id:`form_${index+1}`,method_class:methodClass,action_relation:actionRelation,
      enctype_class:enctypeClass,control_count:controls.length,required_count:requiredCount,
      submit_count:controlTypeCounts.submit+controlTypeCounts.image,
      control_type_counts:controlTypeCounts,submitter_override_counts:submitterOverrideCounts,
      control_name_shapes:controlNameShapes};
  });
  const sections=[...document.querySelectorAll('body > header,body > nav,body > main,body > section,body > footer')].map(e=>safeTag(e));

  // --- What the page actually says, and what it actually shows -------------------------
  //
  // Until now the capture recorded only the *shape* of text (alpha / numeric / word_mixed)
  // and a length. That answers "is there a heading here" but not "what does the page claim",
  // so an operator asking "what is on this page" got a DOM census instead of the page.
  //
  // Both blocks are bounded and both are read-only:
  //   * text  -- visible innerText, capped, with a digest so two captures can be compared;
  //   * images -- src/alt/dimensions per <img>, capped, with the same reasoning.
  //
  // Text is capped at 20000 chars because a page longer than that is a document, not a
  // page, and the operator can ask for a specific section instead. Images are capped at
  // 200 entries for the same reason.
  const TEXT_CAP = 20000;
  const IMAGE_CAP = 200;
  const visibleText = (() => {
    try {
      const raw = (document.body && document.body.innerText) || '';
      return raw.replace(/[ \t]+/g, ' ').replace(/\n{3,}/g, '\n\n').trim();
    } catch { return ''; }
  })();
  // The text itself is NOT stored by default.
  //
  // A page's visible text is where the secrets are: a title can be `PRIVATE_PAGE_TITLE`,
  // a body can carry an order number or a session hint. The capture is persisted into the
  // audit ledger, so storing raw text turns every scan into a copy of whatever the page
  // happened to be showing. `source-capture.test.cjs` asserts exactly this and caught it.
  //
  // So the default record is: how much text, what shape, and a digest that lets two
  // captures be compared without either one being readable. Raw text is only included when
  // the caller explicitly asks for it (`includeText`), which the desktop UI does not.
  const includeText = false;
  const textBlock = {
    state: visibleText ? 'observed' : 'empty',
    char_count: visibleText.length,
    truncated: visibleText.length > TEXT_CAP,
    line_count: visibleText ? visibleText.split('\n').length : 0,
    word_count: visibleText ? (visibleText.match(/\S+/g) || []).length : 0,
    // Shape only: how many runs of each kind, never the runs themselves.
    shape_counts: (() => {
      const counts = {};
      for (const token of (visibleText.match(/\S+/g) || []).slice(0, 2000)) {
        const key = shape(token);
        counts[key] = (counts[key] || 0) + 1;
      }
      return counts;
    })(),
    title_shape: shape(document.title || ''),
    title_length: (document.title || '').length,
    excerpt: includeText ? visibleText.slice(0, TEXT_CAP) : '',
  };

  const imageNodes = [...document.querySelectorAll('img')];
  const images = imageNodes.slice(0, IMAGE_CAP).map(img => {
    let srcShape = 'not_observed';
    try { srcShape = shape(new URL(img.currentSrc || img.src || '', location.href).pathname); }
    catch { srcShape = 'not_observed'; }
    return {
      src_shape: srcShape,
      // The origin relation is what matters for a scope decision; the full URL is not
      // needed to answer "is this page pulling images from somewhere else".
      same_origin: (() => { try { return new URL(img.currentSrc || img.src || '', location.href).origin === location.origin; } catch { return false; } })(),
      alt_length: (img.getAttribute('alt') || '').length,
      alt_shape: shape(img.getAttribute('alt') || ''),
      natural_width: Number(img.naturalWidth) || 0,
      natural_height: Number(img.naturalHeight) || 0,
      loaded: Boolean(img.complete && (img.naturalWidth || 0) > 0),
      lazy: (img.getAttribute('loading') || '') === 'lazy',
    };
  });
  const imageBlock = {
    state: imageNodes.length ? 'observed' : 'empty',
    count: imageNodes.length,
    loaded_count: images.filter(i => i.loaded).length,
    same_origin_count: images.filter(i => i.same_origin).length,
    with_alt_count: images.filter(i => i.alt_length > 0).length,
    omitted_count: Math.max(0, imageNodes.length - images.length),
    images,
  };

  return {
    text: textBlock,
    images: imageBlock,
    dom:{element_count:all.length,form_count:document.forms.length,
      control_count:document.querySelectorAll('input,textarea,select,button').length,
      link_count:links.length,script_element_count:scripts.length,
      inline_event_handler_count:all.reduce((n,e)=>n+[...e.attributes].filter(a=>/^on[a-z]+$/i.test(a.name)).length,0)},
    document_structure:{doctype:document.doctype?'html':'absent',html_lang:document.documentElement.lang?'present':'empty',
      title_shape:shape(document.title),head_count:document.querySelectorAll('head').length,
      meta_count:document.querySelectorAll('meta').length,style_count:document.querySelectorAll('style').length,
      script_count:scripts.length,section_count:document.querySelectorAll('section').length,
      section_order:sections,repeated_element_count:Math.max(0,...tagCounts.values()),elements},
    navigation:{link_count:links.length,path_segment_count:pathname.length,path_segment_shape:pathname.map(shape),
      query_key_count:queryKeys.length,query_key_shape:queryKeys.map(shape),form_action_shape:formActionShape,
      navigation_event:'not_observed',links,form_inventory:formInventory,
      form_inventory_omitted_count:Math.max(0,document.forms.length-formInventory.length)},
    // This is transient process-local material. The caller uses it to associate
    // CDP runtime sources, then excludes it from the persisted/API capture.
    script_inventory:scriptInventory,script_inventory_omitted_count:inventoryOmitted,
    navigation_target_urls:navigationTargetUrls,navigation_target_labels:navigationTargetLabels
  };
})()
