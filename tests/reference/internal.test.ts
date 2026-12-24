// Some visualizers build their own data. This file saves that data so generate.py can feed it to the real libraries.
//   EXPORT=1 npx vitest run tests/reference/internal.test.ts   writes internal.json
// Without EXPORT it checks that internal.json still matches the generators.
import { existsSync, readFileSync, writeFileSync } from 'node:fs'
import { expect, it } from 'vitest'
import { driftData } from '../../src/engine/algorithms/advanced'
import { heldOut, knobData, markData } from '../../src/engine/algorithms/basics'
import { hourData, PIPE } from '../../src/engine/algorithms/concepts'
import { selectData } from '../../src/engine/algorithms/foundations'
import { limeModel, limeSample, multiData, svdImage } from '../../src/engine/algorithms/models-extra'
import { regData } from '../../src/engine/algorithms/regression'
import cancer from '../../src/content/data/cancer.json'
import diabetes from '../../src/content/data/diabetes.json'
import iris from '../../src/content/data/iris.json'
import { gridWorld, moons, series, twoClassOverlap } from '../../src/engine/datasets'
import { makeFolds } from '../../src/engine/experiments'

const c = [0.6, 0.4], Z = limeSample(2, c)
const data = {
  hours: hourData(6), multi: multiData(1), pipe: PIPE, reg: regData(2), select: selectData(9), drift: driftData(120, 0.6), series: series(60, 7), grid: gridWorld(),
  svd: Object.fromEntries(['face', 'cross', 'plaid', 'noise'].map(k => [k, svdImage(k)])),
  folds: { iris: makeFolds('classify', iris.y, 5, 1), cancer: makeFolds('classify', cancer.y, 5, 1), diabetes: makeFolds('regress', diabetes.y, 5, 1) },
  supervised: { pts: twoClassOverlap(60, 7, 1.9), ...heldOut(60, 0.3, 3) }, marks: markData(7), knobs: knobData(7), log: { pts: moons(60, 4, 0.4), ...heldOut(60, 0.3, 42) },
  lime: { c, Z, p: Z.map(q => limeModel(q[0], q[1])) },
}
const file = 'tests/reference/internal.json'
it('saved data matches the generators', () => {
  const text = JSON.stringify(data)
  if (process.env.EXPORT) writeFileSync(file, `${text}\n`)
  expect(existsSync(file)).toBe(true)
  expect(JSON.parse(readFileSync(file, 'utf8'))).toEqual(JSON.parse(text))
})
