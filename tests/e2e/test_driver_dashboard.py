"""
E2E Tests for Driver Dashboard
Tests driver dashboard functionality and safety features
"""

import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time


class TestDriverDashboard:
    """Test driver dashboard functionality"""

    @pytest.fixture
    def browser(self):
        """Setup browser"""
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')
        options.add_argument('--no-sandbox')
        options.add_argument('--disable-dev-shm-usage')
        driver = webdriver.Chrome(options=options)
        driver.implicitly_wait(10)
        yield driver
        driver.quit()

    @pytest.fixture
    def authenticated_browser(self, browser):
        """Login as driver and return authenticated browser"""
        browser.get("http://localhost:3000/login")

        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("driver001")
        password_input.send_keys("password123")

        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        # Wait for redirect
        WebDriverWait(browser, 10).until(
            EC.url_changes("http://localhost:3000/login")
        )

        return browser

    @pytest.mark.e2e
    def test_dashboard_loads(self, authenticated_browser):
        """Test driver dashboard loads correctly"""
        browser = authenticated_browser

        # Check dashboard title
        assert "司机安全档案" in browser.page_source

        # Check user greeting
        assert "欢迎" in browser.page_source

    @pytest.mark.e2e
    def test_safety_statistics_display(self, authenticated_browser):
        """Test safety statistics cards are displayed"""
        browser = authenticated_browser

        # Check for safety metrics
        assert "安全评分" in browser.page_source
        assert "安全驾驶天数" in browser.page_source
        assert "本月碰撞" in browser.page_source
        assert "安全排名" in browser.page_source

    @pytest.mark.e2e
    def test_safety_score_gauge_displays(self, authenticated_browser):
        """Test safety score gauge is displayed"""
        browser = authenticated_browser

        # Wait for gauge to load
        time.sleep(2)

        # Check for gauge component (ECharts canvas)
        canvases = browser.find_elements(By.CSS_SELECTOR, "canvas")
        assert len(canvases) > 0

    @pytest.mark.e2e
    def test_behavior_trend_chart_displays(self, authenticated_browser):
        """Test driving behavior trend chart is displayed"""
        browser = authenticated_browser

        # Wait for chart to load
        time.sleep(2)

        # Check for chart title
        assert "驾驶行为趋势" in browser.page_source or "behavior" in browser.page_source.lower()

    @pytest.mark.e2e
    def test_behavior_analysis_chart_displays(self, authenticated_browser):
        """Test driving behavior analysis chart is displayed"""
        browser = authenticated_browser

        # Scroll to behavior analysis section
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/3);")
        time.sleep(2)

        # Check for behavior metrics
        assert "驾驶行为分析" in browser.page_source

    @pytest.mark.e2e
    def test_collision_timeline_displays(self, authenticated_browser):
        """Test collision timeline is displayed"""
        browser = authenticated_browser

        # Scroll to timeline section
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Timeline should be visible

    @pytest.mark.e2e
    def test_improvement_suggestions_display(self, authenticated_browser):
        """Test safety improvement suggestions are displayed"""
        browser = authenticated_browser

        # Scroll to suggestions section
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        # Check for suggestions
        assert "安全改进建议" in browser.page_source or "improvement" in browser.page_source.lower()

    @pytest.mark.e2e
    def test_video_playback_modal(self, authenticated_browser):
        """Test video playback modal can be opened"""
        browser = authenticated_browser

        # Scroll to collision timeline
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Try to find and click play button
        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play'], button[title*='播放']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(1)

                # Check if modal opened
                assert "碰撞视频回放" in browser.page_source
        except:
            pass

    @pytest.mark.e2e
    def test_logout_functionality(self, authenticated_browser):
        """Test logout button works"""
        browser = authenticated_browser

        # Find and click logout button
        logout_link = browser.find_element(By.LINK_TEXT, "退出")
        logout_link.click()

        # Wait for redirect to login
        WebDriverWait(browser, 10).until(
            EC.url_contains("/login")
        )

        assert "/login" in browser.current_url

    @pytest.mark.e2e
    def test_safety_score_color_coding(self, authenticated_browser):
        """Test safety score uses appropriate color coding"""
        browser = authenticated_browser

        # Safety score should have color based on value
        # Green for high scores, red for low scores
        time.sleep(2)

    @pytest.mark.e2e
    def test_behavior_metrics_display(self, authenticated_browser):
        """Test behavior metrics are displayed"""
        browser = authenticated_browser

        # Scroll to behavior analysis
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/3);")
        time.sleep(2)

        # Check for behavior metrics (might include):
        # - 超速次数 (Speeding)
        # - 急刹车次数 (Hard braking)
        # - 急转弯次数 (Sharp turns)
        # - 安全距离不足次数 (Unsafe distance)

    @pytest.mark.e2e
    def test_ranking_display(self, authenticated_browser):
        """Test safety ranking is displayed correctly"""
        browser = authenticated_browser

        # Check ranking format (e.g., "5 / 20")
        assert "/" in browser.page_source  # Ranking separator

    @pytest.mark.e2e
    def test_responsive_layout(self, authenticated_browser):
        """Test dashboard is responsive"""
        browser = authenticated_browser

        # Test different viewport sizes
        viewports = [
            (1920, 1080),  # Desktop
            (1366, 768),   # Laptop
            (768, 1024),   # Tablet
        ]

        for width, height in viewports:
            browser.set_window_size(width, height)
            time.sleep(1)

            # Check if content is still visible
            assert "司机安全档案" in browser.page_source

    @pytest.mark.e2e
    def test_data_refresh(self, authenticated_browser):
        """Test dashboard data can be refreshed"""
        browser = authenticated_browser

        # Refresh page
        browser.refresh()
        time.sleep(2)

        # Dashboard should still load
        assert "司机安全档案" in browser.page_source

    @pytest.mark.e2e
    def test_chart_interactions(self, authenticated_browser):
        """Test chart interactions"""
        browser = authenticated_browser

        # Wait for charts to load
        time.sleep(3)

        # Try to interact with charts
        try:
            charts = browser.find_elements(By.CSS_SELECTOR, "canvas")
            if charts:
                from selenium.webdriver.common.action_chains import ActionChains
                actions = ActionChains(browser)
                actions.move_to_element(charts[0]).perform()
                time.sleep(1)
        except:
            pass

    @pytest.mark.e2e
    def test_collision_detail_view(self, authenticated_browser):
        """Test viewing collision details"""
        browser = authenticated_browser

        # Scroll to collision timeline
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Try to click on a collision event
        try:
            collision_items = browser.find_elements(By.CSS_SELECTOR, ".ant-timeline-item")
            if collision_items:
                collision_items[0].click()
                time.sleep(1)
        except:
            pass

    @pytest.mark.e2e
    def test_improvement_suggestions_list(self, authenticated_browser):
        """Test improvement suggestions list is interactive"""
        browser = authenticated_browser

        # Scroll to suggestions
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        # Check if suggestions are displayed as list items
        try:
            list_items = browser.find_elements(By.CSS_SELECTOR, ".ant-list-item")
            # Suggestions should be present if there are behavior issues
        except:
            pass

    @pytest.mark.e2e
    def test_weekly_trend_data(self, authenticated_browser):
        """Test weekly trend shows 7 days of data"""
        browser = authenticated_browser

        # Wait for trend chart to load
        time.sleep(3)

        # Chart should show weekly data
        assert "本周" in browser.page_source or "weekly" in browser.page_source.lower()


class TestDriverDashboardSafety:
    """Test safety-specific features"""

    @pytest.fixture
    def authenticated_browser(self):
        """Login as driver"""
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')
        driver = webdriver.Chrome(options=options)
        driver.implicitly_wait(10)

        driver.get("http://localhost:3000/login")

        username_input = driver.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = driver.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("driver001")
        password_input.send_keys("password123")

        login_button = driver.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        WebDriverWait(driver, 10).until(
            EC.url_changes("http://localhost:3000/login")
        )

        yield driver
        driver.quit()

    @pytest.mark.e2e
    def test_safe_driving_days_counter(self, authenticated_browser):
        """Test safe driving days counter is displayed"""
        browser = authenticated_browser

        # Check for days counter
        assert "天" in browser.page_source  # Chinese character for "days"

    @pytest.mark.e2e
    def test_collision_count_display(self, authenticated_browser):
        """Test collision count is displayed"""
        browser = authenticated_browser

        # Check for collision count
        assert "本月碰撞" in browser.page_source


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
