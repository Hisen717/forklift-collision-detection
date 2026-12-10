import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom'
import { Layout } from 'antd'
import Login from './pages/Login'
import SupervisorDashboard from './pages/supervisor/Dashboard'
import DriverDashboard from './pages/driver/Dashboard'
import CollisionList from './pages/CollisionList'
import VideoList from './pages/VideoList'
import { useAuthStore } from './services/authStore'

const { Content } = Layout

function App() {
  const { isAuthenticated, user } = useAuthStore()

  return (
    <BrowserRouter>
      <Layout style={{ minHeight: '100vh' }}>
        <Content>
          <Routes>
            <Route path="/login" element={<Login />} />

            {isAuthenticated ? (
              <>
                {user?.role === 'supervisor' || user?.role === 'admin' ? (
                  <>
                    <Route path="/supervisor/dashboard" element={<SupervisorDashboard />} />
                    <Route path="/collisions" element={<CollisionList />} />
                    <Route path="/videos" element={<VideoList />} />
                    <Route path="/" element={<Navigate to="/supervisor/dashboard" replace />} />
                  </>
                ) : (
                  <>
                    <Route path="/driver/dashboard" element={<DriverDashboard />} />
                    <Route path="/collisions" element={<CollisionList />} />
                    <Route path="/" element={<Navigate to="/driver/dashboard" replace />} />
                  </>
                )}
              </>
            ) : (
              <Route path="*" element={<Navigate to="/login" replace />} />
            )}
          </Routes>
        </Content>
      </Layout>
    </BrowserRouter>
  )
}

export default App
