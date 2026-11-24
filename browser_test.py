from selenium import webdriver
from selenium.webdriver.firefox.options import Options

opt = Options()

driver = webdriver.Firefox(options=opt)

try:
    driver.get("http://127.0.0.1:8000")
    print("Browser started.")
    print("Title: ", driver.title)
    input("Press any key to terminate browser.")
finally:
    driver.quit()
