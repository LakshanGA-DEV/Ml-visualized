// Builds Jupyter notebooks (nbformat 4) from the lesson scripts.
export interface NbTopic { code: string; title: string; python: string; note?: string }
const lines = (s: string) => s.split('\n').map((l, i, a) => (i < a.length - 1 ? `${l}\n` : l))
export function notebookOf(topics: NbTopic[]): string {
  const cells = topics.flatMap(t => [
    { cell_type: 'markdown', id: `${t.code}-text`, metadata: {}, source: lines(`## ${t.code} ${t.title}${t.note ? `\n\n${t.note}` : ''}`) },
    { cell_type: 'code', id: `${t.code}-code`, execution_count: null, metadata: {}, outputs: [], source: lines(t.python) },
  ])
  return JSON.stringify({ cells, metadata: { kernelspec: { display_name: 'Python 3', language: 'python', name: 'python3' }, language_info: { name: 'python' } }, nbformat: 4, nbformat_minor: 5 }, null, 1)
}
