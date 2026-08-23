import { useEffect } from 'react'
import { Link, Route, Routes } from 'react-router-dom'
import { Navigation, OverviewRoute, PlaceholderRoute } from './routes'
import { loadTypeGpuWhenAvailable } from '../scene/typegpu/capability'

export function App() {
  useEffect(() => {
    void loadTypeGpuWhenAvailable()
  }, [])

  return <div className="app-shell">
    <header className="topbar">
      <Link className="brand" to="/">UAV / evaluation instrument</Link>
      <Navigation />
    </header>
    <main className="app-main">
      <Routes>
        <Route path="/" element={<OverviewRoute />} />
        <Route path="/replay" element={<PlaceholderRoute title="Replay"><span>Replay will show a bounded, inspectable campaign trace after a completed job.</span></PlaceholderRoute>} />
        <Route path="/analytics" element={<PlaceholderRoute title="Analytics"><span>Analytics will compare completed campaign distributions and failure counts.</span></PlaceholderRoute>} />
        <Route path="/ablations" element={<PlaceholderRoute title="Ablations"><span>Ablations will compare each sensor-set hypothesis against the paired full system.</span></PlaceholderRoute>} />
      </Routes>
    </main>
  </div>
}
