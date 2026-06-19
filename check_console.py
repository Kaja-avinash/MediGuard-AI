"""
Script to check browser console messages and errors.
"""

import asyncio
from playwright.async_api import async_playwright

async def main():
    async with async_playwright() as pw:
        browser = await pw.chromium.launch(headless=True)
        page = await browser.new_page(viewport={"width": 1440, "height": 900})
        
        # Listen to console events
        page.on("console", lambda msg: print(f"Console [{msg.type}]: {msg.text}"))
        page.on("pageerror", lambda err: print(f"Page error: {err}"))
        
        print("-> Navigating to http://localhost:8502...")
        try:
            await page.goto("http://localhost:8502", wait_until="load", timeout=30000)
            print("-> Page loaded. Waiting 5 seconds...")
            await page.wait_for_timeout(5000)
            
            # Check for main components
            print("\n=== SELECTORS CHECK ===")
            sidebar_count = await page.locator("section[data-testid='stSidebar']").count()
            main_count = await page.locator("section[data-testid='stMain']").count()
            print(f"stSidebar count: {sidebar_count}")
            print(f"stMain count: {main_count}")
            
            body_html = await page.evaluate("() => document.body.innerHTML")
            print(f"Body HTML length: {len(body_html)}")
            
        except Exception as e:
            print(f"Navigation failed: {e}")
            
        await browser.close()

if __name__ == "__main__":
    asyncio.run(main())
