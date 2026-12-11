"""Verify Flowchart Studio on desktop and mobile-size Chromium viewports."""
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from playwright.sync_api import sync_playwright, expect
import os
import struct

ROOT = Path(__file__).resolve().parents[1]
with ThreadingHTTPServer(('127.0.0.1',0),partial(SimpleHTTPRequestHandler,directory=ROOT)) as server:
    Thread(target=server.serve_forever,daemon=True).start()
    url=f'http://127.0.0.1:{server.server_port}/web/studio/'
    with sync_playwright() as p:
        browser=p.chromium.launch(executable_path=os.getenv('CHROMIUM_EXECUTABLE'))
        for width in (390,1280):
            page=browser.new_page(viewport={'width':width,'height':860},accept_downloads=True)
            requests=[]
            page.on('request',lambda req:requests.append(req.url))
            page.goto(url)
            page.locator('#diagram-title').fill('தமிழ் சோதனை')
            page.locator('#diagram-steps').fill('திட்டத்தைக் காண்க\nகேள்வி கேளுங்கள்\nபதிலைப் படியுங்கள்')
            page.get_by_role('button',name='Update diagram').click()
            expect(page.locator('#diagram')).to_have_attribute('aria-label','தமிழ் சோதனை flowchart with 3 steps')
            with page.expect_download() as png:
                page.locator('#png').click()
            content=png.value.path().read_bytes()
            assert content.startswith(b'\x89PNG\r\n\x1a\n') and struct.unpack('>II',content[16:24])==(800,900)
            assert page.evaluate('document.documentElement.scrollWidth===innerWidth')
            if page.locator('#video').is_enabled():
                with page.expect_download(timeout=15000) as vid:
                    page.locator('#video').click()
                content=vid.value.path().read_bytes()
                assert len(content)>4000 and (content.startswith(bytes.fromhex('1A45DFA3')) or content[4:8]==b'ftyp')
            assert all(req.startswith(url.split('/web/')[0]) for req in requests)
            page.close()
        browser.close()
