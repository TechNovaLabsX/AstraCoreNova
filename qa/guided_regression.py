from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from threading import Thread
import os,sys
from playwright.sync_api import expect,sync_playwright

def run(url):
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=os.getenv("CHROMIUM_EXECUTABLE"))
        for w in [390,1280]:
            page=b.new_page(viewport={"width":w,"height":880},accept_downloads=True)
            page.add_init_script("""if(!localStorage.getItem('regression-seeded')) {
              localStorage.setItem('regression-seeded','yes');
              localStorage.setItem('astra-workspace-v1',JSON.stringify({selected:'retained',chats:[{id:'retained',title:'Kept chat',rows:[{role:'user',text:'Saved draft'}]}],prefs:{mode:'experimental',size:'large',length:110}}));
            }""")
            page.goto(url)
            expect(page.locator('#status')).to_contain_text('INT8 ready')
            expect(page.locator('#messages')).to_contain_text('Saved draft')
            def send(q):
                page.locator('#prompt').fill(q)
                page.get_by_role('button',name='Send',exact=True).click(timeout=1800)
                return page.locator('#messages article.assistant').last
            if '--repro' in sys.argv:
                result=send('Hi').locator('span').inner_text()
                assert 'at a isdnu as tadunt rei' in result,result
                print(f'REPRO {w}px: legacy Experimental preference produces the reported greeting instead of a guided answer.')
                page.close()
                continue
            expect(send("Hi")).to_contain_text("Hi! I’m AstraCoreNova")
            expect(send("வணக்கம்")).to_contain_text("வணக்கம்! நான் AstraCoreNova")
            expect(send("என் chat-ஐ எப்படி சேமிப்பது?")).to_contain_text("இந்த browser-லேயே சேமிக்கப்படும்")
            if w==390:page.locator('#nav').click()
            page.locator('#settings-toggle').click()
            page.get_by_text("Model and response",exact=True).click()
            page.locator('#answer-mode').select_option('experimental')
            page.locator('#settings-back').click()
            page.locator('#settings-back').click()
            if w==390 and page.locator('#drawer-close').is_visible():page.locator('#drawer-close').click()
            expect(page.locator('#compose-mode')).to_be_visible()
            sample=send('Hi')
            expect(sample).to_contain_text('Experimental sample (not an answer)')
            expect(page.locator('#compose-mode')).to_be_hidden()
            expect(send("Hello")).to_contain_text("Hi! I’m AstraCoreNova")
            page.route('**/models/*',lambda route:route.abort())
            page.reload()
            expect(page.locator('#status')).to_contain_text('Checkpoint unavailable')
            expect(page.locator('#messages')).to_contain_text('Experimental sample (not an answer)')
            expect(page.locator('#messages')).to_contain_text('Saved draft')
            expect(send('வணக்கம்')).to_contain_text('வணக்கம்! நான் AstraCoreNova')
            print(f'PASS {w}px: legacy preference, chat retention, both greetings, Tamil history help, one-shot Experimental label, and Guided without checkpoint.')
            page.close()
        b.close()
if __name__=='__main__':
    argv=[a for a in sys.argv[1:] if not a.startswith('--')]
    if argv and argv[0].startswith('https://'):
        run(argv[0])
    else:
        root=Path(argv[0]).resolve() if argv else Path(__file__).resolve().parents[1]
        with ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=root)) as h:
            Thread(target=h.serve_forever,daemon=True).start()
            run(f'http://127.0.0.1:{h.server_port}/web/workspace/')
