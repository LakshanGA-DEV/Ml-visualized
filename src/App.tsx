import { Component, lazy, Suspense, type ReactNode, useEffect, useRef } from 'react'
import { Link, Navigate, Route, Routes, useLocation, useNavigationType, useParams, useSearchParams } from 'react-router-dom'
import { TOPIC_BY_CODE } from './content/topics'
import { ALGO_BY_ID, algosForTopic } from './engine/registry'
import Home from './pages/Home'
import Shell from './ui/Shell'

const Algorithms = lazy(() => import('./pages/Algorithms'))
const Visualizer = lazy(() => import('./pages/Visualizer'))
const Datasets = lazy(() => import('./pages/Datasets'))
const Experiments = lazy(() => import('./pages/Experiments'))
const Learn = lazy(() => import('./pages/Learn'))
const Lesson = lazy(() => import('./pages/Lesson'))
const Notebook = lazy(() => import('./pages/Notebook'))
const Progress = lazy(() => import('./pages/Progress'))
const Showcase = lazy(() => import('./pages/Showcase'))
const ModuleTour = lazy(() => import('./pages/ModuleTour'))

/** New pages open at the top; Back and Forward keep the position the browser remembers. */
function ScrollToTop() {
  const { pathname } = useLocation(), how = useNavigationType(), last = useRef(pathname)
  // only for another page: a tour or a filter that rewrites its own address must not move you
  useEffect(() => { if (last.current !== pathname && how !== 'POP') window.scrollTo(0, 0); last.current = pathname }, [pathname, how])
  return null
}

/** Links from version 1 (#/t/M057?algo=kmeans&p=…) still work. */
function OldLink() {
  const { code = '' } = useParams(), [sp] = useSearchParams(), c = code.toUpperCase()
  const algo = sp.get('algo') ?? algosForTopic(c)[0]?.id
  if (!TOPIC_BY_CODE[c]) return <Navigate to="/learn" replace />
  if (sp.get('tab') === 'summary' || !ALGO_BY_ID[algo] || (!sp.get('algo') && !sp.get('p') && !sp.get('tab'))) return <Navigate to={`/learn/${c}`} replace />
  const tab = sp.get('tab') === 'data' ? 'data' : sp.get('tab') === 'complexity' ? 'cost' : '', q = new URLSearchParams({ ...(tab && { tab }), ...(sp.get('p') && { p: sp.get('p')! }) })
  return <Navigate to={`/visualizer/${algo}${q.size ? `?${q}` : ''}`} replace />
}

class Boundary extends Component<{ children: ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) { return { err } }
  render() {
    if (this.state.err) return <div className="page-title"><h1>This page hit an error</h1><p>{this.state.err.message}. Your progress is saved. Reload the page, or go back home.</p><p className="row-gap"><button className="btn primary" onClick={() => window.location.reload()}>Reload</button><Link className="btn" to="/">Home</Link></p></div>
    return this.props.children
  }
}

export default function App() {
  const { pathname } = useLocation()
  return (
    <Shell>
      <ScrollToTop />
      <Boundary key={pathname}>
        <Suspense fallback={<div className="loading-bar page-load" role="status" aria-label="Loading" />}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/algorithms" element={<Algorithms />} />
            <Route path="/visualizer/:id?" element={<Visualizer />} />
            <Route path="/datasets" element={<Datasets />} />
            <Route path="/experiments" element={<Experiments />} />
            <Route path="/learn" element={<Learn />} />
            <Route path="/learn/:code" element={<Lesson />} />
            <Route path="/notebook" element={<Notebook />} />
            <Route path="/progress" element={<Progress />} />
            <Route path="/showcase" element={<Showcase />} />
            <Route path="/showcase/:moduleId" element={<ModuleTour />} />
            <Route path="/t/:code" element={<OldLink />} />
            <Route path="/lab" element={<Navigate to="/datasets?id=add" replace />} />
            <Route path="*" element={<div className="page-title"><h1>Page not found</h1><p><Link className="btn" to="/">Home</Link></p></div>} />
          </Routes>
        </Suspense>
      </Boundary>
    </Shell>
  )
}
