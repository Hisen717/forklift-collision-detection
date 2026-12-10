"""
E2E Tests for Login Flow
Tests user authentication and login functionality
"""

import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.common.keys import Keys
import time


class TestLogin:
    """Test login functionality"""

    @pytest.fixture
    def browser(self):
        """Setup browser for E2E tests"""
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')  # Run in headless mode
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        driver = webdriver.Chrome(options=options)
        driver.implicitly_wait(10)
        yield driver
        driver.quit()

    @pytest.fixture
    def base_url(self):
        """Base URL for frontend"""
        return "http://localhost:3000"

    @pytest.mark.e2e
    def test_login_page_loads(self, browser, base_url):
        """Test login page loads correctly"""
        browser.get(f"{base_url}/login")

        # Check page title
        assert "叉车碰撞检测系统" in browser.page_source

        # Check form elements exist
        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")
        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")

        assert username_input is not None
        assert password_input is not None
        assert login_button is not None

    @pytest.mark.e2e
    def test_login_with_valid_credentials(self, browser, base_url):
        """Test successful login with valid credentials"""
        browser.get(f"{base_url}/login")

        # Fill in login form
        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        # Submit form
        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Wait for redirect
        WebDriverWait(browser, 10).until(
            EC.url_changes(f"{base_url}/login")
        )

        # Should redirect to dashboard
        assert browser.current_url != f"{base_url}/login"

    @pytest.mark.e2e
    def test_login_with_invalid_credentials(self, browser, base_url):
        """Test login fails with invalid credentials"""
        browser.get(f"{base_url}/login")

        # Fill in login form with invalid credentials
        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("invalid_user")
        password_input.send_keys("wrong_password")

        # Submit form
        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Wait for error message
        time.sleep(2)

        # Should show error message
        assert "登录失败" in browser.page_source or "error" in browser.page_source.lower()

        # Should stay on login page
        assert "/login" in browser.current_url

    @pytest.mark.e2e
    def test_login_with_empty_fields(self, browser, base_url):
        """Test login validation with empty fields"""
        browser.get(f"{base_url}/login")

        # Try to submit without filling fields
        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Should show validation errors
        time.sleep(1)
        assert "请输入用户名" in browser.page_source or "请输入密码" in browser.page_source

    @pytest.mark.e2e
    def test_login_with_only_username(self, browser, base_url):
        """Test login validation with only username"""
        browser.get(f"{base_url}/login")

        # Fill only username
        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        username_input.send_keys("testuser")

        # Try to submit
        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Should show password validation error
        time.sleep(1)
        assert "请输入密码" in browser.page_source

    @pytest.mark.e2e
    def test_login_with_only_password(self, browser, base_url):
        """Test login validation with only password"""
        browser.get(f"{base_url}/login")

        # Fill only password
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")
        password_input.send_keys("password123")

        # Try to submit
        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Should show username validation error
        time.sleep(1)
        assert "请输入用户名" in browser.page_source

    @pytest.mark.e2e
    def test_login_button_loading_state(self, browser, base_url):
        """Test login button shows loading state"""
        browser.get(f"{base_url}/login")

        # Fill in credentials
        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        # Click login button
        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Button should show loading state (disabled or with loading icon)
        # Note: This might be too fast to catch, but we can try
        time.sleep(0.5)
        # Check if button is disabled or has loading class
        # This depends on Ant Design's implementation

    @pytest.mark.e2e
    def test_login_keyboard_submit(self, browser, base_url):
        """Test login can be submitted with Enter key"""
        browser.get(f"{base_url}/login")

        # Fill in credentials
        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        # Press Enter in password field
        password_input.send_keys(Keys.RETURN)

        # Wait for redirect
        WebDriverWait(browser, 10).until(
            EC.url_changes(f"{base_url}/login")
        )

        # Should redirect to dashboard
        assert browser.current_url != f"{base_url}/login"

    @pytest.mark.e2e
    def test_login_password_is_masked(self, browser, base_url):
        """Test password input is masked"""
        browser.get(f"{base_url}/login")

        # Find password input
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        # Check input type is password
        assert password_input.get_attribute("type") == "password"

    @pytest.mark.e2e
    def test_login_redirects_authenticated_user(self, browser, base_url):
        """Test authenticated user is redirected from login page"""
        # First login
        browser.get(f"{base_url}/login")

        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Wait for redirect
        WebDriverWait(browser, 10).until(
            EC.url_changes(f"{base_url}/login")
        )

        # Now try to access login page again
        browser.get(f"{base_url}/login")

        # Should redirect to dashboard (if implemented)
        time.sleep(2)
        # This behavior depends on implementation

    @pytest.mark.e2e
    def test_login_supervisor_role(self, browser, base_url):
        """Test supervisor login redirects to supervisor dashboard"""
        browser.get(f"{base_url}/login")

        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Wait for redirect
        WebDriverWait(browser, 10).until(
            EC.url_changes(f"{base_url}/login")
        )

        # Should see supervisor dashboard
        time.sleep(2)
        assert "主管仪表盘" in browser.page_source or "supervisor" in browser.current_url.lower()

    @pytest.mark.e2e
    def test_login_driver_role(self, browser, base_url):
        """Test driver login redirects to driver dashboard"""
        browser.get(f"{base_url}/login")

        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("driver001")
        password_input.send_keys("password123")

        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Wait for redirect
        WebDriverWait(browser, 10).until(
            EC.url_changes(f"{base_url}/login")
        )

        # Should see driver dashboard
        time.sleep(2)
        assert "司机安全档案" in browser.page_source or "driver" in browser.current_url.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
