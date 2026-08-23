import { NavLink, useSearchParams } from 'react-router-dom'
import { AblationView } from '../features/ablation/AblationView'
import { AnalyticsView } from '../features/analytics/AnalyticsView'
import { MissionOverview } from '../features/overview/MissionOverview'
import { ReplayView } from '../features/replay/ReplayView'

export function OverviewRoute() {
  const [params, setParams] = useSearchParams()
  return <MissionOverview
    selectedJobId={params.get('job')}
    onJobSelected={(jobId) => setParams({ job: jobId }, { replace: true })}
  />
}

export function ReplayRoute() {
  return <ReplayView />
}

export function AnalyticsRoute() {
  return <AnalyticsView />
}

export function AblationsRoute() {
  return <AblationView />
}

export function Navigation({ jobId = null }: { jobId?: string | null }) {
  const path = (value: string) => jobId ? `${value}?job=${encodeURIComponent(jobId)}` : value
  return <nav aria-label="Simulator sections">
    <NavLink to={path('/')} end>Overview</NavLink>
    <NavLink to={path('/replay')}>Replay</NavLink>
    <NavLink to={path('/analytics')}>Analytics</NavLink>
    <NavLink to={path('/ablations')}>Sensor impact</NavLink>
  </nav>
}
