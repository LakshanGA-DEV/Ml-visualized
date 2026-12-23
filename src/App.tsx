import { Component, lazy, Suspense, useEffect, type ReactNode } from 'react'
import { Link, NavLink, Route, Routes, useLocation, useNavigationType } from 'react-router-dom'
import Board from './pages/Board'
import { doneCount, useStore } from './store'

const TopicPage = lazy(() => import('./pages/TopicPage'))
const Lab = lazy(() => import('./pages/Lab'))

/** New pages open at the top; Back and Forward keep the position the browser remembers. */
function ScrollToTop() {
  const { pathname } = useLocation()
  const how = useNavigationType()
  useEffect(() => { if (how !== 'POP') window.scrollTo(0, 0) }, [pathname, how])
  return null
}

class Boundary extends Component<{ children: ReactNode }, { err: Error | null }> {
  state = { err: null as Error | null }
  static getDerivedStateFromError(err: Error) { return { err } }
  render() {
    if (this.state.err) return (
      <div className="page-title">
        <h1>This view hit an error</h1>
        <p>{this.state.err.message}. Go back to the board and open the topic again; your progress is saved.</p>
        <p><a className="btn" href="#/" onClick={() => this.setState({ err: null })}>Back to the board</a></p>
      </div>
    )
    return this.props.children
  }
}

export default function App() {
  const progress = useStore(s => s.progress)
  return (
    <>
      <header className="topbar">
        <Link to="/" className="wordmark" aria-label="ML Visualized home">
          <span className="wordmark-glyph" aria-hidden="true"><i /><i /><i /><i /></span>
          ML Visualized
        </Link>
        <nav className="topnav" aria-label="Main">
          <NavLink to="/" end>Board</NavLink>
          <NavLink to="/lab">Problem Lab</NavLink>
        </nav>
        <span className="topbar-progress"><b>{doneCount(progress)}</b><span className="long"> of 85 squares finished</span><span className="short">/85</span></span>
      </header>
      <main>
        <Boundary>
          <ScrollToTop />
          <Suspense fallback={<div className="loading-bar" style={{ marginTop: 24 }} role="status" aria-label="Loading" />}>
            <Routes>
              <Route path="/" element={<Board />} />
              <Route path="/t/:code" element={<TopicPage />} />
              <Route path="/lab" element={<Lab />} />
              <Route path="*" element={<div className="page-title"><h1>No square here</h1><p><Link className="btn" to="/">Back to the board</Link></p></div>} />
            </Routes>
          </Suspense>
        </Boundary>
      </main>
    </>
  )
}
