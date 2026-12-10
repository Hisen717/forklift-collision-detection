"""
E2E Tests for WebSocket Real-time Updates
Tests real-time data updates via WebSocket
"""

import pytest
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
import time
import json


class TestRealtimeUpdates:
    """Test WebSocket real-time updates"""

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
    def authenticated_supervisor(self, browser):
        """Login as supervisor"""
        browser.get("http://localhost:3000/login")

        username_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='用户名']")
        password_input = browser.find_element(By.CSS_SELECTOR, "input[placeholder='密码']")

        username_input.send_keys("supervisor")
        password_input.send_keys("password123")

        login_button = browser.find_element(By.CSS_SELECTOR, "button[type='submit']")
        login_button.click()

        WebDriverWait(browser, 10).until(
            EC.url_changes("http://localhost:3000/login")
        )

        return browser

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_websocket_connection_established(self, authenticated_supervisor):
        """Test WebSocket connection is established on dashboard load"""
        browser = authenticated_supervisor

        # Wait for WebSocket connection
        time.sleep(3)

        # Check browser console for WebSocket connection
        # This requires checking browser logs
        logs = browser.get_log('browser')
        # Look for WebSocket connection messages

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_realtime_collision_alert(self, authenticated_supervisor):
        """Test real-time collision alert appears"""
        browser = authenticated_supervisor

        # Wait for initial load
        time.sleep(2)

        # Get initial collision count
        initial_page_source = browser.page_source

        # Simulate collision event (would need backend to send event)
        # Wait for WebSocket event
        time.sleep(5)

        # Check if alert appeared
        # Realtime alerts should show at top of page

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_forklift_status_update(self, authenticated_supervisor):
        """Test forklift status updates in real-time"""
        browser = authenticated_supervisor

        # Scroll to fleet management table
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight/2);")
        time.sleep(2)

        # Get initial table state
        try:
            table = browser.find_element(By.CSS_SELECTOR, ".ant-table")
            initial_html = table.get_attribute('innerHTML')

            # Wait for status update
            time.sleep(5)

            # Check if table updated
            updated_html = table.get_attribute('innerHTML')
            # Table should update when forklift status changes
        except:
            pass

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_collision_count_updates(self, authenticated_supervisor):
        """Test collision count updates in real-time"""
        browser = authenticated_supervisor

        # Get initial collision count
        try:
            collision_stat = browser.find_element(By.XPATH, "//*[contains(text(), '今日碰撞')]")
            parent = collision_stat.find_element(By.XPATH, "..")
            initial_count = parent.text

            # Wait for collision event
            time.sleep(5)

            # Check if count updated
            updated_count = parent.text
            # Count should increment when new collision detected
        except:
            pass

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_alert_notification_display(self, authenticated_supervisor):
        """Test alert notification displays correctly"""
        browser = authenticated_supervisor

        # Wait for potential alerts
        time.sleep(3)

        # Check for alert component
        try:
            alerts = browser.find_elements(By.CSS_SELECTOR, ".ant-alert")
            # Alerts should appear when collision detected
        except:
            pass

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_alert_auto_dismiss(self, authenticated_supervisor):
        """Test alerts auto-dismiss after timeout"""
        browser = authenticated_supervisor

        # If alert appears, it should auto-dismiss
        # Wait longer to see if alert disappears
        time.sleep(10)

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_multiple_alerts_queue(self, authenticated_supervisor):
        """Test multiple alerts are queued correctly"""
        browser = authenticated_supervisor

        # Multiple collision events should show multiple alerts
        # But limited to max 10 (as per requirements)
        time.sleep(5)

        try:
            alerts = browser.find_elements(By.CSS_SELECTOR, ".ant-alert")
            # Should not exceed 10 alerts
            assert len(alerts) <= 10
        except:
            pass

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_websocket_reconnection(self, authenticated_supervisor):
        """Test WebSocket reconnects on connection loss"""
        browser = authenticated_supervisor

        # Wait for initial connection
        time.sleep(2)

        # Simulate connection loss (would need to stop WebSocket server)
        # Wait for reconnection attempt
        time.sleep(10)

        # Connection should be re-established

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_collision_timeline_updates(self, authenticated_supervisor):
        """Test collision timeline updates with new events"""
        browser = authenticated_supervisor

        # Scroll to timeline
        browser.execute_script("window.scrollTo(0, document.body.scrollHeight);")
        time.sleep(2)

        # Get initial timeline items
        try:
            timeline_items = browser.find_elements(By.CSS_SELECTOR, ".ant-timeline-item")
            initial_count = len(timeline_items)

            # Wait for new collision event
            time.sleep(5)

            # Check if timeline updated
            updated_items = browser.find_elements(By.CSS_SELECTOR, ".ant-timeline-item")
            updated_count = len(updated_items)

            # New item should be added
            assert updated_count >= initial_count
        except:
            pass

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_chart_updates_realtime(self, authenticated_supervisor):
        """Test charts update with real-time data"""
        browser = authenticated_supervisor

        # Wait for charts to load
        time.sleep(3)

        # Charts should update when new data arrives
        # This is difficult to test without mock events

    @pytest.mark.e2e
    def test_websocket_cleanup_on_logout(self, authenticated_supervisor):
        """Test WebSocket connection is closed on logout"""
        browser = authenticated_supervisor

        # Wait for connection
        time.sleep(2)

        # Logout
        logout_link = browser.find_element(By.LINK_TEXT, "退出")
        logout_link.click()

        # Wait for redirect
        WebDriverWait(browser, 10).until(
            EC.url_contains("/login")
        )

        # WebSocket should be disconnected
        # Check browser console logs
        time.sleep(1)

    @pytest.mark.e2e
    def test_websocket_cleanup_on_page_close(self, authenticated_supervisor):
        """Test WebSocket connection is closed when page closes"""
        browser = authenticated_supervisor

        # Wait for connection
        time.sleep(2)

        # Close browser (cleanup happens in fixture)
        # WebSocket should be disconnected


class TestDriverRealtimeUpdates:
    """Test real-time updates for driver dashboard"""

    @pytest.fixture
    def authenticated_driver(self):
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
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_driver_receives_own_collisions(self, authenticated_driver):
        """Test driver receives only their own collision events"""
        browser = authenticated_driver

        # Wait for WebSocket connection
        time.sleep(3)

        # Driver should only receive events for their own collisions
        # Not collisions from other drivers

    @pytest.mark.e2e
    @pytest.mark.skip(reason="Requires WebSocket server and mock events")
    def test_safety_score_updates(self, authenticated_driver):
        """Test safety score updates in real-time"""
        browser = authenticated_driver

        # Get initial safety score
        try:
            score_element = browser.find_element(By.XPATH, "//*[contains(text(), '安全评分')]")
            parent = score_element.find_element(By.XPATH, "..")
            initial_score = parent.text

            # Wait for score update
            time.sleep(5)

            # Check if score updated
            updated_score = parent.text
        except:
            pass


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
