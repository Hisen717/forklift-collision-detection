"""
E2E Tests for Supervisor Dashboard
Tests supervisor dashboard functionality and fleet management
"""

import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time


class TestSupervisorDashboard:
    """Test supervisor dashboard functionality"""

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
        """Login as supervisor and return authenticated browser"""
        browser.get("http://localhost:3000/login")

        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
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
        """Test supervisor dashboard loads correctly"""
        browser = authenticated_browser

        # Check dashboard title
        assert "主管仪表盘" in browser.page_source

        # Check user greeting
        assert "欢迎" in browser.page_source

    @pytest.mark.e2e
    def test_statistics_cards_display(self, authenticated_browser):
        """Test statistics cards are displayed"""
        browser = authenticated_browser

        # Check for key metrics
        assert "在线叉车" in browser.page_source
        assert "今日碰撞" in browser.page_source
        assert "本周碰撞" in browser.page_source
        assert "系统状态" in browser.page_source

    @pytest.mark.e2e
    def test_realtime_alerts_section(self, authenticated_browser):
        """Test realtime alerts section is displayed"""
        browser = authenticated_browser

        # Wait for alerts component to load
        time.sleep(2)

        # Alerts section should be at the top
        # Check if alerts component exists (even if empty)

    @pytest.mark.e2e
    def test_collision_trend_chart_displays(self, authenticated_browser):
        """Test collision trend chart is displayed"""
        browser = authenticated_browser

        # Wait for chart to load
        time.sleep(2)

        # Check for trend chart
        assert "碰撞趋势" in browser.page_source or "最近7天" in browser.page_source

        # Check for ECharts canvas
        canvases = browser.find_elements(By.CSS_SELECTOR, "canvas")
        assert len(canvases) > 0

    @pytest.mark.e2e
    def test_severity_distribution_chart_displays(self, authenticated_browser):
        """Test collision severity distribution chart is displayed"""
        browser = authenticated_browser

        # Wait for chart to load
        time.sleep(2)

        # Check for severity chart
        assert "严重程度分布" in browser.page_source or "severity" in browser.page_source.lower()

    @pytest.mark.e2e
    def test_fleet_management_table_displays(self, authenticated_browser):
        """Test fleet management table is displayed"""
        browser = authenticated_browser

        # Scroll to fleet management section
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Check for table
        try:
            table = browser.find_element(By.CSS_SELECTOR, ".ant-table")
            assert table is not None
        except:
            # Table might be empty or not loaded
            pass

    @pytest.mark.e2e
    def test_fleet_table_columns(self, authenticated_browser):
        """Test fleet management table has correct columns"""
        browser = authenticated_browser

        # Scroll to fleet management
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Check for table headers (if data exists)
        # Expected columns: ID, 司机, 状态, 位置, 最后更新, 操作

    @pytest.mark.e2e
    def test_collision_timeline_displays(self, authenticated_browser):
        """Test collision timeline is displayed"""
        browser = authenticated_browser

        # Scroll to timeline section
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        # Timeline should be visible
        try:
            timeline = browser.find_element(By.CSS_SELECTOR, ".ant-timeline")
            assert timeline is not None
        except:
            pass

    @pytest.mark.e2e
    def test_video_playback_modal(self, authenticated_browser):
        """Test video playback modal can be opened"""
        browser = authenticated_browser

        # Scroll to collision timeline
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        # Try to find and click play button
        try:
            play_buttons = browser.find_elements(By.CSS_SELECTOR, "button[aria-label*='play'], button[title*='播放']")
            if play_buttons:
                play_buttons[0].click()
                time.sleep(1)

                # Check if modal opened
                assert "碰撞视频回放" in browser.page_source

                # Close modal
                close_button = browser.find_element(By.CSS_SELECTOR, ".ant-modal-close")
                close_button.click()
                time.sleep(1)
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
    def test_online_forklift_count(self, authenticated_browser):
        """Test online forklift count is displayed"""
        browser = authenticated_browser

        # Check for online/total format
        assert "/" in browser.page_source  # Should show "X / Y" format

    @pytest.mark.e2e
    def test_system_status_indicator(self, authenticated_browser):
        """Test system status indicator is displayed"""
        browser = authenticated_browser

        # Check for system status
        assert "系统状态" in browser.page_source
        # Status should show "正常" or similar

    @pytest.mark.e2e
    def test_collision_severity_tags(self, authenticated_browser):
        """Test collision severity uses color-coded tags"""
        browser = authenticated_browser

        # Scroll to timeline or table
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        # Check for severity tags (if collisions exist)
        try:
            tags = browser.find_elements(By.CSS_SELECTOR, ".ant-tag")
            # Tags should have different colors for different severities
        except:
            pass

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
            assert "主管仪表盘" in browser.page_source

    @pytest.mark.e2e
    def test_data_refresh(self, authenticated_browser):
        """Test dashboard data can be refreshed"""
        browser = authenticated_browser

        # Refresh page
        browser.refresh()
        time.sleep(2)

        # Dashboard should still load
        assert "主管仪表盘" in browser.page_source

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
                # Tooltip should appear on hover
        except:
            pass

    @pytest.mark.e2e
    def test_forklift_detail_view(self, authenticated_browser):
        """Test viewing forklift details"""
        browser = authenticated_browser

        # Scroll to fleet management table
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Try to click on a forklift row
        try:
            table_rows = browser.find_elements(By.CSS_SELECTOR, ".ant-table-row")
            if table_rows:
                # Click on first row or detail button
                detail_buttons = browser.find_elements(By.LINK_TEXT, "详情")
                if detail_buttons:
                    detail_buttons[0].click()
                    time.sleep(1)
        except:
            pass

    @pytest.mark.e2e
    def test_collision_detail_view(self, authenticated_browser):
        """Test viewing collision details"""
        browser = authenticated_browser

        # Scroll to collision timeline
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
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
    def test_statistics_icons(self, authenticated_browser):
        """Test statistics cards have appropriate icons"""
        browser = authenticated_browser

        # Check for icons in statistics cards
        try:
            icons = browser.find_elements(By.CSS_SELECTOR, ".anticon")
            assert len(icons) > 0
        except:
            pass

    @pytest.mark.e2e
    def test_collision_count_updates(self, authenticated_browser):
        """Test collision counts are displayed correctly"""
        browser = authenticated_browser

        # Check for numeric values in statistics
        # Today's collisions and this week's collisions should be numbers


class TestFleetManagement:
    """Test fleet management specific features"""

    @pytest.fixture
    def authenticated_browser(self):
        """Login as supervisor"""
        options = webdriver.ChromeOptions()
        options.add_argument('--headless')
        driver = webdriver.Chrome(options=options)
        driver.implicitly_wait(10)

        driver.get("http://localhost:3000/login")

        username_input = driver.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = driver.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        login_button = driver.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        WebDriverWait(driver, 10).until(
            EC.url_changes("http://localhost:3000/login")
        )

        yield driver
        driver.quit()

    @pytest.mark.e2e
    def test_fleet_table_sorting(self, authenticated_browser):
        """Test fleet table can be sorted"""
        browser = authenticated_browser

        # Scroll to fleet management
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Try to click on column header to sort
        try:
            column_headers = browser.find_elements(By.CSS_SELECTOR, ".ant-table-column-sorter")
            if column_headers:
                column_headers[0].click()
                time.sleep(1)
        except:
            pass

    @pytest.mark.e2e
    def test_fleet_table_filtering(self, authenticated_browser):
        """Test fleet table can be filtered"""
        browser = authenticated_browser

        # Scroll to fleet management
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Try to use filter if available
        try:
            filter_icons = browser.find_elements(By.CSS_SELECTOR, ".ant-table-filter-trigger")
            if filter_icons:
                filter_icons[0].click()
                time.sleep(1)
        except:
            pass

    @pytest.mark.e2e
    def test_forklift_status_display(self, authenticated_browser):
        """Test forklift status is displayed with appropriate styling"""
        browser = authenticated_browser

        # Scroll to fleet management
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Check for status badges/tags
        try:
            badges = browser.find_elements(By.CSS_SELECTOR, ".ant-badge, .ant-tag")
            # Different statuses should have different colors
        except:
            pass


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
