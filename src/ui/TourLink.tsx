import { Link } from 'react-router-dom'
import { Icon } from './icons'

/** The way into the concept tours from Home. */
export default function TourLink() {
  return (
    <Link to="/showcase" className="door tour-link h-orange">
      <Icon name="play" size={46} w={1.4} />
      <span><b>Concept tours</b><small>All 85 topics as short animated panels. Pick a module, press play and watch one idea after another.</small></span>
      <i className="go"><Icon name="arrow" size={18} w={2} /></i>
    </Link>
  )
}
