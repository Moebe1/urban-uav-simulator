import { Link, Route, Routes } from 'react-router-dom'
import { Navigation, OverviewRoute, PlaceholderRoute, ReplayRoute } from './routes'

export function App() {
  return <div className="app-shell">
    <header className="topbar">
      <Link className="brand" to="/">UAV / evaluation instrument</Link>
      <Navigation />
    </header>
    <main className="app-main">
      <Routes>
        <Route path="/" element={<OverviewRoute />} />
        <Route path="/replay" element={<ReplayRoute />} />
        <Route path="/analytics" element={<PlaceholderRoute title="Analytics"><span>Analytics will compare completed campaign distributions and failure counts.</span></PlaceholderRoute>} />
        <Route path="/ablations" element={<PlaceholderRoute title="Ablations"><span>Ablations will compare each sensor-set hypothesis against the paired full system.</span></PlaceholderRoute>} />
      </Routes>
    </main>
  </div>
}
