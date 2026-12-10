from pathlib import Path
from functools import partial
from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from threading import Thread
import os,sys
from playwright.sync_api import sync_playwright,expect
class Handler(SimpleHTTPRequestHandler):
    def log_message(self,*_):pass
root=Path(__file__).resolve().parent
with ThreadingHTTPServer(('127.0.0.1',0),partial(Handler,directory=root)) as srv:
    Thread(target=srv.serve_forever,daemon=True).start()
    origin=f'http://127.0.0.1:{srv.server_port}'
    with sync_playwright() as p:
        b=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_EXECUTABLE'),headless=True)
        for w in (390,1280):
            page=b.new_page(viewport={'width':w,'height':875})
            e,r=[],[];page.on('pageerror',lambda x:e.append(str(x)));page.on('request',lambda x:r.append(x.url))
            page.goto(origin+'/web/')
            expect(page.locator('#status')).to_have_text('Local checkpoint ready.')
            assert page.evaluate('document.documentElement.scrollWidth===innerWidth')
            expect(page.locator('#metrics')).to_contain_text('1927 parameters')
            page.locator('#demo').click()
            page.locator('#generate').click()
            out=page.locator('#messages pre').first.inner_text()
            page.locator('#generate').click()
            assert out==page.locator('#messages pre').first.inner_text()
            expect(page.locator('#messages article')).to_have_count(2)
            if len(sys.argv)>1:page.screenshot(path=sys.argv[1]+f'/interface-{w}.png',full_page=True)
            page.locator('#prompt').fill('<img src=remote>')
            page.locator('#generate').click()
            expect(page.locator('#messages article').first).to_contain_text('<img src=remote>')
            assert not page.locator('#messages img').count()
            page.locator('#clear').click()
            expect(page.locator('#messages article')).to_have_count(0)
            assert not e and all(u.startswith(origin) for u in r),(e,r)
            print(f'PASS {w}px: checkpoint loaded, seeded output, safe prompt text, clearing and no outside requests.')
            page.close()
        b.close()
