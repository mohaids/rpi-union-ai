import undetected_chromedriver as uc
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC

import time
import requests

options = uc.ChromeOptions()

options.add_argument("--window-size=1920,1080")  # Optional but helps evade bot detection

# Selenium Manager handles the driver automatically
driver = uc.Chrome(options=options, version_main=149)
base_link = "https://digitalassets.archives.rpi.edu/do/235be3d2-f018-48af-a413-b50e16dd6dc7?page="

# iterate through all the pages of the poly
for i in range(29, 31):
    driver.get(base_link + str(i))
    time.sleep(2) # absolutely necessary to not get slammed by anti-botting
    print(driver.title)

    # getting all the editions on the page (should be 50)
    links = driver.find_elements(By.CSS_SELECTOR, 'h2 a[href^="/do"]')

    hrefs = [link.get_attribute("href") for link in links]

    for pure_link in hrefs:
        print(pure_link)
        driver.get(pure_link)

        buttons = driver.find_elements(By.CSS_SELECTOR, 'button.btn.btn-primary.dropdown-toggle')
        download_files_btn = None
        for btn in buttons:
            if "Download Files" in btn.text:
                download_files_btn = btn
                break

        download_files_btn.click()

        wait = WebDriverWait(driver, 10)
        download_link = wait.until(
            EC.element_to_be_clickable((By.XPATH, '//button[contains(text(), "Download Files")]/following-sibling::div//a[contains(@href, "/do")]'))
        )

        href = download_link.get_attribute("href")
        print("Found:", href)

        # get cookies + headers from chrome selenium to pass to requests()
        cookies = {c['name']: c['value'] for c in driver.get_cookies()}
        user_agent = driver.execute_script("return navigator.userAgent;")
        headers = {
            "User-Agent": user_agent,
            "Referer": pure_link,
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Accept-Encoding": "gzip, deflate, br",
            "Connection": "keep-alive",
        }

        # use Session(), which is stateful
        session = requests.Session()
        session.headers.update(headers)
        session.cookies.update(cookies)

        try:
            r = session.get(href, timeout=60, stream=True)
            r.raise_for_status()

            filename = href.split("/")[-1]
            filepath = f"./missing_wave_pdfs/{filename}"
            with open(filepath, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192): # 8KB
                    f.write(chunk)

            print(f"Downloaded: {filename}")

        except requests.exceptions.RequestException as e:
            print(f"requests failed ({e}), falling back to browser download...")

            driver.get(href)
            time.sleep(5)  # wait for browser to trigger download
            print(f"Browser navigated to download URL for: {filename}")

        time.sleep(1)

driver.quit()