from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

from playwright.sync_api import expect, sync_playwright


ROOT = Path(__file__).resolve().parents[1]


def run(origin):
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for width in (390, 1280):
            page = browser.new_page(viewport={"width": width, "height": 880})
            errors, requests = [], []
            page.on("pageerror", lambda error: errors.append(str(error)))
            page.on("request", lambda req: requests.append(req.url))
            page.goto(origin + "/web/workspace/")
            expect(page.locator("#status")).to_contain_text("INT8 ready")
            assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
            logo = page.get_by_role("img", name="AstraCoreNova by TechNova Labs")
            expect(logo).to_be_visible()
            expect(logo).to_have_attribute("src", "astracorenova-logo.png")
            assert logo.evaluate("(im) => im.complete && im.naturalWidth === 1024")
            if width == 390:
                page.evaluate("""() => {
                    const a=new Event('touchstart'), b=new Event('touchend');
                    Object.defineProperty(a,'touches',{value:[{clientX:8,clientY:190}]});
                    Object.defineProperty(b,'changedTouches',{value:[{clientX:140,clientY:193}]});
                    document.dispatchEvent(a);document.dispatchEvent(b);
                }""")
                expect(page.locator("#nav")).to_have_attribute("aria-expanded", "true")
            assert page.evaluate("getComputedStyle(document.documentElement).colorScheme") == "light"
            if width == 390:
                assert page.evaluate("Math.abs(document.querySelector('#sidebar').getBoundingClientRect().width - innerWidth/2) < 2")
            assert page.locator("#more-toggle").count() == 0
            page.get_by_role("button", name="Settings", exact=True).click()
            expect(page.get_by_role("dialog", name="Settings")).to_be_visible()
            assert page.evaluate("""() => {
              const r=document.querySelector('#settings-card').getBoundingClientRect();
              return Math.abs(r.width-innerWidth)<2 && Math.abs(r.height-innerHeight)<2;
            }""")
            assert page.evaluate("document.querySelector('#settings-search').getBoundingClientRect().bottom > innerHeight - 96")
            assert page.locator(".settings-row svg").count() >= 10
            page.locator("#settings-search").fill("appearance")
            expect(page.get_by_text("General", exact=True)).to_be_visible()
            expect(page.get_by_text("Model and response", exact=True)).not_to_be_visible()
            page.locator("#settings-search").fill("")
            page.get_by_text("General", exact=True).click()
            page.locator("#text-size").select_option("large")
            page.get_by_role("button", name="Back from settings").click()
            page.get_by_text("Model and response", exact=True).click()
            page.locator("#reply-length").select_option("60")
            expect(page.locator("html")).to_have_attribute("data-chat-text", "large")
            page.get_by_role("button", name="Back from settings").click()
            page.get_by_text("Chats and folders", exact=True).click()
            page.get_by_text("Manage folders", exact=True).click()
            page.locator("#folder-name").fill("Research")
            page.get_by_role("button", name="Add", exact=True).click()
            page.get_by_role("button", name="Back from settings").click()
            page.get_by_role("button", name="Back from settings").click()
            page.get_by_role("button", name="New chat").click()
            if width == 390:
                page.get_by_role("button", name="Chats", exact=True).click()
            page.get_by_role("button", name="Settings", exact=True).click()
            if not page.locator("#move").is_visible():
                if not page.get_by_text("Chat settings", exact=True).is_visible():
                    page.get_by_text("Chats and folders", exact=True).click()
                page.get_by_text("Chat settings", exact=True).click()
            page.locator("#move").select_option("Research")
            page.get_by_role("button", name="Pin chat", exact=True).click()
            page.get_by_role("button", name="Back from settings").click()
            page.get_by_role("button", name="Back from settings").click()
            expect(page.locator("#pinned-group")).to_be_visible()
            if width == 390:
                page.get_by_role("button", name="Close chat history").click()
            page.locator("#attach summary").click()
            for label in ("Camera", "Photos", "Files"):
                expect(page.get_by_role("button", name=label, exact=True)).to_be_visible()
            assert page.locator("#camera").get_attribute("capture") == "environment"
            page.locator("#prompt").click()
            expect(page.locator("#attach")).not_to_have_attribute("open", "")
            page.locator("#attach summary").click()
            with page.expect_file_chooser() as chooser:
                page.get_by_role("button", name="Files", exact=True).click()
            chooser.value.set_files({"name": "fixture.txt", "mimeType": "text/plain", "buffer": b"not model input"})
            expect(page.locator("#attachments")).to_contain_text("fixture.txt")
            page.locator("#prompt").fill("<img src=remote>")
            page.get_by_role("button", name="Send", exact=True).click()
            expect(page.locator("#messages article")).to_have_count(2)
            expect(page.locator("#messages")).to_contain_text("<img src=remote>")
            expect(page.locator("#messages")).to_contain_text("fixture.txt")
            assert page.locator("#messages img").count() == 0
            page.locator("#model").select_option("float")
            expect(page.locator("#status")).to_contain_text("Original ready")
            page.reload()
            expect(page.locator("#messages article")).to_have_count(2)
            expect(page.locator("html")).to_have_attribute("data-chat-text", "large")
            if width == 390:
                page.get_by_role("button", name="Chats", exact=True).click()
            expect(page.locator("#pinned")).to_contain_text("<img src=remote>")
            page.get_by_role("button", name="Settings", exact=True).click()
            page.get_by_text("Chats and folders", exact=True).click()
            page.get_by_text("Chat settings", exact=True).click()
            expect(page.locator("#move")).to_have_value("Research")
            page.get_by_role("button", name="Back from settings").click()
            page.get_by_role("button", name="Back from settings").click()
            if width == 390 and page.locator("#drawer-close").is_visible():
                page.locator("#drawer-close").click()
            for q,answer in [
                ("என் chat-ஐ எப்படி சேமிப்பது?", "இந்த browser-லேயே சேமிக்கப்படும்"),
                ("ஒரு chat-ஐ pin செய்வது எப்படி?", "Pin chat"),
                ("உரையாடலை எப்படிப் பதிவிறக்குவது?", "JSON file"),
                ("How do I pin a chat?", "Pin chat"),
                ("செவ்வாயின் நிலவுகள் என்ன?", "உறுதியான பதில்"),
            ]:
                page.locator("#prompt").fill(q)
                page.get_by_role("button", name="Send", exact=True).click()
                expect(page.locator("#messages article.assistant").last).to_contain_text(answer)
            if width == 390 and not page.get_by_role("button", name="Search chats", exact=True).is_visible():
                page.get_by_role("button", name="Chats", exact=True).click()
            page.get_by_role("button", name="Search chats", exact=True).click()
            page.locator("#search").fill("impossible title")
            expect(page.locator("#history")).to_contain_text("No chats match.")
            assert not errors and all(u.startswith(origin) for u in requests), (errors, requests)
            print(f"PASS {width}px: local INT8/float, folder, persistence, search, local file picker, and safe message text.")
            page.close()
        browser.close()


if __name__ == "__main__":
    with ThreadingHTTPServer(("127.0.0.1", 0), partial(SimpleHTTPRequestHandler, directory=ROOT)) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        run(f"http://127.0.0.1:{server.server_port}")
