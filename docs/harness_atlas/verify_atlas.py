"""Focused artifact QA, independent of Isaac/API. Writes only atlas receipts/shots."""
from pathlib import Path
import hashlib, json, re, urllib.parse
from playwright.sync_api import sync_playwright
ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
SHOTS=OUT/'shots';SHOTS.mkdir(exist_ok=True)
report={'checks':[], 'viewports':[], 'console_errors':[], 'failed_requests':[]}
def check(name,value,detail=None):
    report['checks'].append({'name':name,'ok':bool(value),'detail':detail})
    if not value: print('FAIL',name,detail)
page_text=(OUT/'index.html').read_text(encoding='utf-8')
# Every emitted local href must lead to an existing file (anchors may be viewer-dependent).
hrefs=re.findall(r'href="([^"]+)"',page_text)
missing=[]
for href in hrefs:
    url=urllib.parse.urlsplit(href)
    if href.startswith('#') or url.scheme in {'http','https','data'}:continue
    if url.scheme=='file':
        path=urllib.parse.unquote(url.path)
        if re.match(r'^/[A-Za-z]:',path):path=path[1:]
        p=Path(path)
    else:p=OUT/urllib.parse.unquote(url.path)
    if not p.exists():missing.append(str(p))
check('all_local_link_targets_exist',not missing,{'links':len(hrefs),'missing':missing})
manifest=json.loads((OUT/'source_manifest.json').read_text(encoding='utf-8'))
bad=[r['path'] for r in manifest['files'] if hashlib.sha256((ROOT/r['path']).read_bytes()).hexdigest()!=r['sha256']]
check('all_source_hashes_match',not bad,{'count':len(manifest['files']),'mismatches':bad})
snap=json.loads((OUT/'samples/snapshot_full.json').read_text(encoding='utf-8'))
intent=json.loads((OUT/'samples/global_intent.json').read_text(encoding='utf-8'))
dec=json.loads((OUT/'samples/decision_v2.json').read_text(encoding='utf-8'))
check('sample_snapshot_intent_decision_anchor',snap['metadata']['snapshot_id']==intent['snapshot_id']==dec['based_on']['snapshot_id'])
check('candidate_present_in_snapshot',dec['action']['candidate_id'] in {r['candidate_id'] for r in snap['candidate_views']['candidate_list']})
check('no_embedded_api_secret_pattern',not any(re.search(r'\bsk-[A-Za-z0-9_-]{16,}',text) for text in [page_text]+[p.read_text(encoding='utf-8') for p in (OUT/'samples').glob('*.json')]))
check('toy_f1_formula',abs((2*(2/3)*(2/4)/((2/3)+(2/4)))-(4/7))<1e-12)
check('toy_chamfer_units',abs((sum([1,3,20])/3+sum([1,2,6,30])/4)/2-8.875)<1e-12)
pixel=json.loads((OUT/'samples/sensor_point_example.json').read_text(encoding='utf-8'))
check('pixel_source_hash',hashlib.sha256((ROOT/pixel['source']).read_bytes()).hexdigest()==pixel['source_sha256'])
check('historical_empty_point_image_disclosed','no_points' in page_text and '此处保留真实空图' in page_text)
with sync_playwright() as pw:
    browser=pw.chromium.launch(channel='chrome')
    page=browser.new_page(viewport={'width':1440,'height':900})
    page.on('pageerror',lambda e:report['console_errors'].append(str(e)))
    page.on('requestfailed',lambda r:report['failed_requests'].append(r.url))
    page.goto((OUT/'index.html').as_uri(),wait_until='load')
    page.locator('img').evaluate_all('(imgs)=>imgs.forEach(i=>i.loading="eager")')
    page.wait_for_function('Array.from(document.images).every(i=>i.complete&&i.naturalWidth>0)',timeout=15000)
    check('all_images_load',page.locator('img').evaluate_all('(imgs)=>imgs.every(i=>i.complete&&i.naturalWidth>0)'))
    # Node details: pointer and keyboard use the same behavior.
    page.locator('#node-vlm').click()
    check('diagram_node_click', '策略不创造地图' in page.locator('#node-detail').inner_text())
    page.locator('#node-sensor').focus();page.keyboard.press('Enter')
    check('diagram_node_keyboard','观测不是' in page.locator('#node-detail').inner_text())
    page.locator('#node-maps').click()
    # Tabs, keyboard roving focus and panel visibility.
    page.locator('#tab-intent').click()
    check('intent_tab',page.locator('#panel-intent').is_visible() and not page.locator('#panel-input').is_visible())
    page.locator('#tab-intent').focus();page.keyboard.press('ArrowRight')
    check('tab_keyboard',page.locator('#tab-decision').get_attribute('aria-selected')=='true')
    page.locator('#tab-input').click()
    # Search is a real focus-managed dialog, not ornamental chrome.
    page.keyboard.press('Control+k')
    check('search_shortcut_opens',page.locator('#search-dialog').is_visible())
    page.locator('#search-input').fill('质量');page.keyboard.press('Enter')
    check('search_navigation',page.url.endswith('#quality') and not page.locator('#search-dialog').is_visible())
    page.locator('.image-open').first.click()
    check('image_zoom_dialog',page.locator('#image-dialog').is_visible() and page.locator('#large-image').evaluate('(i)=>i.naturalWidth>0'))
    page.keyboard.press('Escape')
    # Opening the long implementation details must not break page width.
    page.evaluate('document.activeElement.blur()')
    page.locator('details').evaluate_all('(ds)=>ds.forEach(d=>d.open=true)')
    for width in [320,375,414,768,1280,1440,1920]:
        page.set_viewport_size({'width':width,'height':900 if width>=900 else 844})
        page.mouse.move(width-1,1)
        page.evaluate('window.scrollTo(0,0)')
        dims=page.evaluate('''()=>({width:innerWidth,scroll:document.documentElement.scrollWidth,body:document.body.scrollWidth})''')
        report['viewports'].append(dims)
        check(f'no_page_overflow_{width}',dims['scroll']<=width and dims['body']<=width,dims)
        page.screenshot(path=str(SHOTS/f'width-{width}.png'))
    page.locator('details').evaluate_all('(ds)=>ds.forEach(d=>d.open=false)')
    page.set_viewport_size({'width':1440,'height':900})
    # Real computed colors converted via canvas, not OKLCH lightness as a contrast proxy.
    contrast_js='''()=>{const canvas=document.createElement('canvas');canvas.width=1;canvas.height=1;const ctx=canvas.getContext('2d',{willReadFrequently:true});function rgb(s){ctx.clearRect(0,0,1,1);ctx.fillStyle=s;ctx.fillRect(0,0,1,1);return [...ctx.getImageData(0,0,1,1).data].slice(0,3).map(v=>v/255);}function lum(c){return c.map(v=>v<=.04045?v/12.92:((v+.055)/1.055)**2.4).reduce((s,v,i)=>s+v*[.2126,.7152,.0722][i],0);}return ['body','h1','.eyebrow','.small','.primary','pre','figcaption','nav a','#theme'].map(sel=>{let el=document.querySelector(sel),s=getComputedStyle(el),b=el;while(b&&getComputedStyle(b).backgroundColor==='rgba(0, 0, 0, 0)')b=b.parentElement;let bg=b?getComputedStyle(b).backgroundColor:getComputedStyle(document.documentElement).backgroundColor;let a=lum(rgb(s.color)),z=lum(rgb(bg));return {selector:sel,foreground:s.color,background:bg,ratio:(Math.max(a,z)+.05)/(Math.min(a,z)+.05)};});}'''
    # Sample settled theme states, not intermediate 150 ms transition colors.
    page.emulate_media(reduced_motion='reduce')
    for theme in ['light','dark']:
        page.evaluate('(t)=>document.documentElement.dataset.theme=t',theme)
        pairs=page.evaluate(contrast_js)
        report[theme+'_contrast']=pairs
        check(theme+'_body_contrast',all(p['ratio']>=4.5 for p in pairs),pairs)
        page.evaluate('window.scrollTo(0,0)')
        page.screenshot(path=str(SHOTS/f'{theme}-overview.png'))
    page.evaluate("document.documentElement.dataset.theme='light'")
    page.locator('.system-map').screenshot(path=str(SHOTS/'architecture-overview.png'))
    page.locator('#theme').click()
    check('theme_button',page.locator('html').get_attribute('data-theme')=='dark')
    page.locator('#theme').click()
    for section in ['data','quality','vlm','state']:
        page.locator('#'+section).scroll_into_view_if_needed()
        page.screenshot(path=str(SHOTS/f'{section}-desktop.png'))
    for tab in ['intent','decision']:
        page.locator('#tab-'+tab).click()
        page.locator('#panel-'+tab+' h3').scroll_into_view_if_needed()
        page.screenshot(path=str(SHOTS/f'vlm-{tab}.png'))
    page.locator('#tab-input').click()
    page.emulate_media(reduced_motion='reduce')
    check('reduced_motion',page.locator('#theme').evaluate('(e)=>getComputedStyle(e).transitionDuration')=='0s')
    check('no_runtime_errors',not report['console_errors'],report['console_errors'])
    check('no_failed_requests',not report['failed_requests'],report['failed_requests'])
    browser.close()
report['ok']=all(r['ok'] for r in report['checks'])
(OUT/'qa_report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps({'ok':report['ok'],'passed':sum(c['ok'] for c in report['checks']),'total':len(report['checks']),'receipt':str(OUT/'qa_report.json')},ensure_ascii=False))
raise SystemExit(0 if report['ok'] else 1)
