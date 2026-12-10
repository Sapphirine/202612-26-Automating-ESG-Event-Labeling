/* ESGnews Daily Report frontend: reads the REST API v1 (docs/spec.pdf, /docs of the running API).
 * Settings are in config.js. In mode "demo" the data below is used; it is entirely fictional and never presented as real news.
 */
(() => {
  "use strict";
  const cfg = window.ESG_CONFIG || {mode:"demo", apiBase:"/api/v1", pageSize:50, timeZone:"America/New_York"};
  const isDemo = cfg.mode !== "api";
  const LIMIT = Math.min(200, Math.max(1, Number(cfg.pageSize) || 50));
  const TZ = cfg.timeZone || "America/New_York";
  const base = String(cfg.apiBase || "").replace(/\/+$/, "");
  const $ = (id) => document.getElementById(id);
  const state = {view:"daily", date:"", history:[], health:null, meta:{issues:[],scopes:[],impact_types:[]}, header:null, list:{total:0,items:[]}, page:0, pillar:"", issues:[], scope:"", impact:"", source:"", q:"", token:0};
  const issueById = new Map();
  const H = (v) => String(v == null ? "" : v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  const fmt = (v) => Number.isFinite(Number(v)) ? Number(v).toLocaleString("en-US") : "—";
  function labelWord(s){return String(s||"").split("_").join(" ").replace(/\b\w/g,m=>m.toUpperCase());}
  function safeHref(link){try{const u=new URL(link);return u.protocol==='https:'||u.protocol==='http:' ? u.href : ''; }catch{return '';}}
  function displayTime(value){
    if(!value) return "Time unavailable";
    const d=new Date(value);
    if(Number.isNaN(d.getTime())) return "Time unavailable";
    try{return new Intl.DateTimeFormat('en-US',{month:'short',day:'numeric',hour:'numeric',minute:'2-digit',timeZone:TZ,timeZoneName:'short'}).format(d)}catch{return d.toISOString()}
  }
  function alertText(message){$('alert-area').textContent=message;$('alert-area').hidden=!message;}
  function updateCountText(){
    const n=state.list.total ?? 0;
    $('result-count').textContent=fmt(n);
    $('date-caption').textContent=(state.date||'No report')+" · Latest first";
  }

  // ----- Deterministic, fictional examples for offline frontend development -----
  const mockMeta = {
    issues:[
      {id:"carbon_emissions",name:"Carbon Emissions",pillar:"E"},
      {id:"toxic_emissions_and_waste",name:"Toxic Emissions & Waste",pillar:"E"},
      {id:"water_stress",name:"Water Stress",pillar:"E"},
      {id:"renewable_energy",name:"Renewable Energy",pillar:"E"},
      {id:"labor_management",name:"Labor Management",pillar:"S"},
      {id:"privacy_and_data_security",name:"Privacy & Data Security",pillar:"S"},
      {id:"product_safety_and_quality",name:"Product Safety & Quality",pillar:"S"},
      {id:"access_to_communications",name:"Access to Communications",pillar:"S"},
      {id:"board",name:"Board",pillar:"G"},
      {id:"business_ethics",name:"Business Ethics",pillar:"G"},
      {id:"tax_transparency",name:"Tax Transparency",pillar:"G"},
      {id:"corporate_behavior",name:"Corporate Behavior",pillar:"G"}
    ],
    scopes:["company","industry","general"],
    impact_types:["opportunity","risk","cannot_distinguish"]
  };
  const examples = [
    {title:"Example: manufacturer outlines new carbon reduction roadmap",issue:"carbon_emissions",impact_type:"opportunity",scope:"company",summary:"A fictional manufacturer describes a multi-year plan to reduce operational emissions. The announcement includes targets and proposed investment priorities."},
    {title:"Example: regulator examines industrial waste management practices",issue:"toxic_emissions_and_waste",impact_type:"risk",scope:"company",summary:"In this made-up article, regulators are reviewing waste-handling procedures at several facilities. The potential environmental impact remains under examination."},
    {title:"Example: water supply concerns affect regional manufacturers",issue:"water_stress",impact_type:"risk",scope:"industry",summary:"This fictional report discusses how lower water availability could affect manufacturing operations and future water management costs."},
    {title:"Example: industry group expands renewable power investments",issue:"renewable_energy",impact_type:"opportunity",scope:"industry",summary:"An invented industry announcement outlines new renewable electricity agreements aimed at lowering reliance on conventional power sources."},
    {title:"Example: workforce agreement introduces updated labor policies",issue:"labor_management",impact_type:"opportunity",scope:"company",summary:"A sample company reports an agreement to improve employee benefits and workplace dialogue. Its eventual business effects have not been measured."},
    {title:"Example: company investigates potential consumer data exposure",issue:"privacy_and_data_security",impact_type:"risk",scope:"company",summary:"A fictional company is investigating reports of unauthorized access to customer information. No real organization or incident is referenced."},
    {title:"Example: product recall prompts additional safety inspection",issue:"product_safety_and_quality",impact_type:"risk",scope:"company",summary:"This invented consumer goods story describes a limited recall followed by a safety review and planned corrective actions."},
    {title:"Example: broadband initiative expands access in rural regions",issue:"access_to_communications",impact_type:"opportunity",scope:"general",summary:"A hypothetical connectivity program is described as expanding affordable broadband access to underserved locations."},
    {title:"Example: board proposes independent oversight committee",issue:"board",impact_type:"opportunity",scope:"company",summary:"An example corporate board proposes more independent oversight and adjustments to governance practices."},
    {title:"Example: inquiry raises concerns over procurement practices",issue:"business_ethics",impact_type:"risk",scope:"company",summary:"In this fictional scenario, an internal review raises potential concerns about procurement oversight and business conduct."},
    {title:"Example: new guidance encourages tax disclosure transparency",issue:"tax_transparency",impact_type:"cannot_distinguish",scope:"general",summary:"A sample policy story describes proposed reporting guidelines without establishing a clear positive or negative impact."},
    {title:"Example: companies discuss updated compliance standards",issue:"corporate_behavior",impact_type:"cannot_distinguish",scope:"industry",summary:"A fictional association statement reviews potential updates to ethical reporting and compliance standards across the industry."}
  ];
  const mockDates=["2026-12-09","2026-12-08","2026-12-07"];
  const sources=["Example Newswire","Sample Market Daily","Demo Business Review","Test Financial Bulletin"];
  const demoArticles = mockDates.flatMap((date, dayIndex)=>{
    const total=[56,21,15][dayIndex];
    return Array.from({length:total},(_,i)=>{
      const item=examples[(i*7+dayIndex*3)%examples.length];
      const maybeSecondary=(i%9===0) ? ["business_ethics","water_stress","labor_management"][i%3] : null;
      const issues=[item.issue,...(maybeSecondary && maybeSecondary!==item.issue?[maybeSecondary]:[])];
      const pillars=[...new Set(issues.map(id=>mockMeta.issues.find(m=>m.id===id)?.pillar||"E"))];
      return {id:`demo-${dayIndex}-${i}`, title:item.title, source:sources[i%sources.length],url:"https://example.com/",published_at:`${date}T${String(22-Math.floor(i/4)).padStart(2,'0')}:${String((i%4)*13).padStart(2,'0')}:00Z`,report_date:date,issues,pillars,scope:item.scope,impact_type:item.impact_type,summary:item.summary};
    });
  });
  const demoReport=(date)=>{
    const articles=demoArticles.filter(a=>a.report_date===date);
    if(!articles.length)return null;
    const by_issue={},by_scope={},by_impact={};
    articles.forEach(a=>{a.issues.forEach(id=>by_issue[id]=(by_issue[id]||0)+1);by_scope[a.scope]=(by_scope[a.scope]||0)+1;by_impact[a.impact_type]=(by_impact[a.impact_type]||0)+1;});
    return {date,fetched:articles.length+32,passed:articles.length+8,article_count:articles.length,by_issue,by_scope,by_impact};
  };
  const demoApi={
    async health(){return {status:"ok",latest_report_date:mockDates[0],model_version:"sample-only"};},
    async meta(){return mockMeta;},
    async reports(){return {items:mockDates.map(date=>({date,article_count:demoReport(date).article_count}))};},
    async report(date){const x=demoReport(date);if(!x){const e=new Error('No report available for this date');e.status=404;throw e;}return x;},
    async articles(params){let rows=demoArticles.filter(a=>a.report_date===params.date);
      if(params.pillar)rows=rows.filter(a=>a.pillars.includes(params.pillar));
      if(params.issues.length)rows=rows.filter(a=>params.issues.some(issue=>a.issues.includes(issue)));
      if(params.scope)rows=rows.filter(a=>a.scope===params.scope);
      if(params.impact)rows=rows.filter(a=>a.impact_type===params.impact);
      if(params.source)rows=rows.filter(a=>(a.source||'').toLowerCase().includes(params.source.toLowerCase()));
      if(params.q)rows=rows.filter(a=>(a.title+' '+a.summary).toLowerCase().includes(params.q.toLowerCase()));
      rows.sort((a,b)=>b.published_at.localeCompare(a.published_at));
      return {total:rows.length,limit:LIMIT,offset:params.offset,items:rows.slice(params.offset,params.offset+LIMIT)};
    }
  };
  async function http(path,params){
    if(!base)throw new Error('No API address configured in config.js.');
    const url=new URL(base+path,window.location.href);
    if(params)Object.entries(params).forEach(([key,v])=>{
      if(Array.isArray(v))v.forEach(item=>url.searchParams.append(key,String(item)));
      else if(v!==undefined&&v!==null&&v!=="")url.searchParams.set(key,String(v));
    });
    const controller=new AbortController();
    const timeout=setTimeout(()=>controller.abort(),12000);
    let response;
    try{response=await fetch(url.href,{headers:{Accept:'application/json'},signal:controller.signal});}
    catch(err){
      if(err.name==='AbortError')throw new Error('API did not respond within 12 seconds.');
      throw new Error('Network request failed. Check the API URL, backend server, and CORS.');
    }finally{clearTimeout(timeout);}
    if(!response.ok){const error=new Error(response.status===404?'Report or endpoint not found (404).':`API request failed (${response.status}).`);error.status=response.status;throw error;}
    try{return await response.json();}catch{throw new Error('Backend returned invalid JSON.');}
  }
  const api = isDemo?demoApi:{
    health:()=>http('/health'),meta:()=>http('/meta'),reports:()=>http('/reports',{limit:100}),
    report:(date)=>http('/reports/'+encodeURIComponent(date)),
    articles:(p)=>http('/articles',{report_date:p.date,issue:p.issues,pillar:p.pillar,scope:p.scope,impact_type:p.impact,source:p.source,q:p.q,sort:'published_desc',limit:LIMIT,offset:p.offset})
  };

  function setupMeta(){
    issueById.clear();(state.meta.issues||[]).forEach(x=>issueById.set(x.id,x));
    const options=(id,items,title)=>{
      const node=$(id);node.innerHTML=`<option value="">${title}</option>`;
      (items||[]).forEach(s=>{const opt=document.createElement('option');opt.value=s;opt.textContent=labelWord(s);node.appendChild(opt);});
    };
    options('scope-filter',state.meta.scopes,'All scopes');
    options('impact-filter',state.meta.impact_types,'All impacts');
    renderIssueOptions();
  }
  function renderIssueOptions(){
    const container=$('issues-list');container.innerHTML='';
    const issues=state.meta.issues||[];
    for(const issue of issues){
      const id='issue-'+issue.id;
      const label=document.createElement('label');
      const check=document.createElement('input');check.type='checkbox';check.value=issue.id;check.id=id;check.checked=state.issues.includes(issue.id);
      check.addEventListener('change',()=>{state.issues=[...container.querySelectorAll('input:checked')].map(x=>x.value);$('issues-selected-count').textContent=state.issues.length?`(${state.issues.length})`:'';updateArticles(true);});
      const span=document.createElement('span');span.textContent=issue.name;
      const count=document.createElement('span');count.className='issue-filter-count';count.textContent=issue.pillar;
      label.append(check,span,count);container.appendChild(label);
    }
    $('issues-selected-count').textContent=state.issues.length?`(${state.issues.length})`:'';
  }
  function renderReportDates(){
    const select=$('report-date');select.innerHTML='';
    state.history.forEach(x=>{const opt=document.createElement('option');opt.value=x.date;opt.textContent=x.date;select.appendChild(opt);});
    if(state.date&&!state.history.some(x=>x.date===state.date)){const opt=document.createElement('option');opt.value=state.date;opt.textContent=state.date;select.prepend(opt);}
    select.value=state.date;
  }
  function renderSummary(){
    const h=state.header;
    $('stat-fetched').textContent=h?fmt(h.fetched):'—';
    $('stat-passed').textContent=h?fmt(h.passed):'—';
    $('stat-articles').textContent=h?fmt(h.article_count):'—';
    $('stat-issues').textContent=h?fmt(Object.values(h.by_issue||{}).filter(Number).length):'—';
    const pct=(a,b)=>b>0?`${Math.round(100*a/b)}%`:'';
    $('note-fetched').textContent=h?'distinct articles':'';
    $('note-passed').textContent=h&&h.fetched>0?`${pct(h.passed,h.fetched)} of fetched`:'';
    $('note-articles').textContent=h&&h.passed>0?`${pct(h.article_count,h.passed)} of passed`:'';
    $('note-issues').textContent=h?'of 35':'';
    const sums={E:0,S:0,G:0};
    if(h)Object.entries(h.by_issue||{}).forEach(([id,n])=>{const key=issueById.get(id)?.pillar;if(key in sums)sums[key]+=Number(n)||0;});
    const max=Math.max(1,...Object.values(sums));
    $('pillar-bars').innerHTML=['E','S','G'].map(p=>`<div><div class="pillar-bar-top"><div class="pillar-label"><span class="pillar-code ${p}">${p}</span>${{E:'Environmental',S:'Social',G:'Governance'}[p]}</div><strong>${fmt(sums[p])}</strong></div><div class="bar-track"><div class="bar-fill ${p}" style="width:${100*sums[p]/max}%"></div></div></div>`).join('');
    const top=h?Object.entries(h.by_issue||{}).sort((a,b)=>b[1]-a[1]).slice(0,4):[];
    $('top-issues').innerHTML=top.length?top.map(([id,count])=>`<div class="top-issue"><div class="top-issue-name"><span class="issue-dot ${H(issueById.get(id)?.pillar||'E')}"></span><span>${H(issueById.get(id)?.name||labelWord(id))}</span></div><span class="top-issue-count">${fmt(count)}</span></div>`).join(''):'<span class="tiny-muted">No tagged issues for this report.</span>';
  }
  function renderArticle(item){
    const pillars=[...new Set((item.pillars||[]).filter(x=>['E','S','G'].includes(x)))];
    const badges=pillars.map(p=>`<span class="card-pillar ${p}">${p}</span>`).join('');
    const issues=(item.issues||[]).map(issue=>{const obj=issueById.get(issue);const pillar=obj?.pillar||'E';return `<span class="issue-chip ${H(pillar)}">${H(obj?.name||labelWord(issue))}</span>`}).join('');
    const href=safeHref(item.url);
    const title=href?`<a href="${H(href)}" target="_blank" rel="noopener noreferrer" aria-label="Open original article in new tab: ${H(item.title)}">${H(item.title)} ↗</a>`:H(item.title);
    return `<article class="article-card"><div class="article-top">${badges}<span class="badge ${H(item.impact_type)}">${H(labelWord(item.impact_type))}</span><span class="badge">${H(labelWord(item.scope))}</span><time class="article-time" datetime="${H(item.published_at)}">${H(displayTime(item.published_at))}</time></div><h3 class="article-title">${title}</h3><div class="article-meta"><strong>${H(item.source||'Unknown source')}</strong> · ${H(item.report_date||'')}</div><p class="article-summary">${H(item.summary||'No summary available.')}</p><div class="article-issues">${issues}</div></article>`;
  }
  function renderArticles(){
    updateCountText();
    const articles=$('articles-list');
    const items=state.list.items||[];
    if(!state.header){articles.innerHTML='<div class="empty-state"><div class="empty-icon">◷</div><strong>No report for this date</strong><p>Choose another date from the report history.</p></div>';$('pagination').hidden=true;return;}
    if(!items.length){articles.innerHTML='<div class="empty-state"><div class="empty-icon">⌕</div><strong>No matching articles</strong><p>Try clearing filters or searching for another keyword.</p></div>';$('pagination').hidden=true;return;}
    articles.innerHTML=items.map(renderArticle).join('');
    const total=Math.max(0,Number(state.list.total)||0), pages=Math.max(1,Math.ceil(total/LIMIT));
    $('pagination').hidden=pages<=1;
    $('pagination-caption').textContent=`Showing ${fmt(state.page*LIMIT+1)}–${fmt(Math.min(total,(state.page+1)*LIMIT))} of ${fmt(total)} articles`;
    $('page-current').textContent=`${state.page+1} / ${pages}`;
    $('page-prev').disabled=state.page===0;
    $('page-next').disabled=state.page>=pages-1;
  }
  async function updateArticles(resetPage=false){
    if(resetPage)state.page=0;
    if(!state.date)return;
    const token=++state.token;
    $('list-status').textContent='Loading news…';
    const params={date:state.date,pillar:state.pillar,issues:[...state.issues],scope:state.scope,impact:state.impact,source:state.source,q:state.q,offset:state.page*LIMIT};
    try{
      const result=await api.articles(params);
      if(token!==state.token)return;
      state.list={total:result.total??0,items:result.items||[]};
      $('list-status').textContent=state.list.total?`${fmt(state.list.total)} article${state.list.total===1?'':'s'} match your filters`:'';
      alertText('');renderArticles();
    }catch(err){if(token!==state.token)return;state.list={total:0,items:[]};$('list-status').textContent='';alertText(`Could not load articles: ${err.message}. Check the API address, CORS settings, and whether the backend is running.`);renderArticles();}
  }
  async function selectDate(date){
    if(!date)return;
    state.date=date;state.page=0;state.token++;
    renderReportDates();
    $('articles-list').innerHTML='';$('list-status').textContent='Loading report…';
    try{state.header=await api.report(date);renderSummary();await updateArticles(true);}
    catch(err){state.header=null;state.list={total:0,items:[]};renderSummary();renderArticles();$('list-status').textContent='';if(err.status===404)alertText('No report exists for this date. Pick another day from Report history.');else alertText(`Could not load report: ${err.message}`);}
  }
  function renderHistory(){
    const list=$('history-list');
    if(!state.history.length){list.innerHTML='<div class="empty-state"><strong>No report history yet</strong><p>The pipeline has not published any daily reports.</p></div>';return;}
    list.innerHTML=state.history.map(item=>`<article class="history-record"><div><strong>${H(item.date)}</strong><p>${fmt(item.article_count)} ESG article${item.article_count===1?'':'s'} available in this daily report</p></div><button type="button" data-open-date="${H(item.date)}">View report →</button></article>`).join('');
    list.querySelectorAll('button[data-open-date]').forEach(btn=>btn.addEventListener('click',async()=>{switchView('daily');await selectDate(btn.dataset.openDate);}));
  }
  function switchView(view){
    state.view=view;
    $('daily-view').hidden=view!=='daily';$('history-view').hidden=view!=='history';$('daily-controls').hidden=view!=='daily';
    $('page-title').textContent=view==='daily'?'Daily ESG Report':'Report History';
    $('breadcrumb-page').textContent=view==='daily'?'Daily report':'Report history';
    $('page-description').textContent=view==='daily'?'Daily news results grouped by ESG category.':'View reports from previous days.';
    for(const v of ['daily','history']){const n=$('nav-'+v);n.classList.toggle('active',v===view);if(v===view)n.setAttribute('aria-current','page');else n.removeAttribute('aria-current');}
    if(view==='history')renderHistory();
    window.scrollTo({top:0,behavior:'smooth'});
  }
  function clearFilters(){
    state.pillar='';state.issues=[];state.scope='';state.impact='';state.source='';state.q='';
    $('search-input').value='';$('source-filter').value='';$('scope-filter').value='';$('impact-filter').value='';
    $('issues-list').querySelectorAll('input').forEach(x=>x.checked=false);
    $('issues-selected-count').textContent='';$('issues-picker').open=false;
    document.querySelectorAll('[data-pillar]').forEach(el=>el.classList.toggle('selected',el.dataset.pillar===''));
    updateArticles(true);
  }
  function bindControls(){
    $('nav-daily').addEventListener('click',()=>switchView('daily'));
    $('nav-history').addEventListener('click',()=>switchView('history'));
    $('report-date').addEventListener('change',e=>selectDate(e.target.value));
    $('refresh-btn').addEventListener('click',()=>refreshAll());
    $('clear-filters').addEventListener('click',clearFilters);
    document.querySelectorAll('[data-pillar]').forEach(btn=>btn.addEventListener('click',()=>{state.pillar=btn.dataset.pillar;document.querySelectorAll('[data-pillar]').forEach(el=>el.classList.toggle('selected',el===btn));updateArticles(true);}));
    $('scope-filter').addEventListener('change',e=>{state.scope=e.target.value;updateArticles(true);});
    $('impact-filter').addEventListener('change',e=>{state.impact=e.target.value;updateArticles(true);});
    let timer;
    $('search-input').addEventListener('input',e=>{clearTimeout(timer);timer=setTimeout(()=>{state.q=e.target.value.trim();updateArticles(true);},350);});
    $('source-filter').addEventListener('input',e=>{clearTimeout(timer);timer=setTimeout(()=>{state.source=e.target.value.trim();updateArticles(true);},350);});
    $('page-prev').addEventListener('click',()=>{if(state.page>0){state.page--;updateArticles();}});
    $('page-next').addEventListener('click',()=>{if((state.page+1)*LIMIT<state.list.total){state.page++;updateArticles();}});
  }
  function setBackendStatus(online,version){
    if(isDemo)return;
    const el=$('server-status');
    el.classList.toggle('live',Boolean(online));
    const dot=document.createElement('span');dot.className='status-dot';
    el.replaceChildren(dot,document.createTextNode(online?` API connected${version?' · '+version:''}`:' API disconnected'));
  }
  async function refreshAll(){
    $('refresh-btn').disabled=true;
    try{
      const [health,meta,hist]=await Promise.all([api.health(),api.meta(),api.reports()]);
      state.health=health;state.meta=meta;
      setBackendStatus(true,String(health.model_version||''));
      state.history=Array.isArray(hist)?hist:(hist.items||[]);
      setupMeta();renderReportDates();
      const current=state.date&&state.history.some(x=>x.date===state.date)?state.date:(health.latest_report_date||state.history[0]?.date||'');
      if(current){await selectDate(current);}else{state.header=null;state.list={total:0,items:[]};renderSummary();renderArticles();}
      if(state.view==='history')renderHistory();
    }catch(err){setBackendStatus(false);alertText(`Could not connect to the backend: ${err.message}. Check that the API is running and that apiBase in config.js is right (a separate host also needs CORS and HTTPS). Demo data is never substituted silently.`);}
    finally{$('refresh-btn').disabled=false;}
  }
  function init(){
    if(!isDemo){$('demo-notice').hidden=true;$('mode-label').textContent='LIVE API';$('mode-label').classList.add('live');$('server-status').classList.add('live');$('server-status').innerHTML='<span class="status-dot"></span> API mode';}
    bindControls();refreshAll();
  }
  init();
})();
