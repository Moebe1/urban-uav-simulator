/**
 * Real TypeGPU render pipeline drawing the sensor-event pulse ring on its own
 * small WebGPU canvas. This module is only ever loaded through the dynamic
 * `loadPulseOverlay` boundary; it must never be imported statically.
 */
import tgpu from 'typegpu'
import * as d from 'typegpu/data'
import type { PulseOverlayHandle, PulseState } from './enhancement'

const Params = d.struct({ progress: d.f32, accepted: d.f32, activeFlag: d.f32 })

export async function createPulseOverlay(canvas: HTMLCanvasElement): Promise<PulseOverlayHandle | null> {
  if (!('gpu' in navigator)) return null
  let root: Awaited<ReturnType<typeof tgpu.init>>
  try {
    root = await tgpu.init()
  } catch {
    return null
  }
  const context = canvas.getContext('webgpu') as GPUCanvasContext | null
  if (!context) {
    root.destroy()
    return null
  }
  const format = navigator.gpu.getPreferredCanvasFormat()
  context.configure({ device: root.device, format, alphaMode: 'premultiplied' })

  const paramsBuffer = root.createBuffer(Params, { progress: 0, accepted: 0, activeFlag: 0 }).$usage('uniform')
  const params = paramsBuffer.as('uniform')

  const vertex = tgpu.vertexFn({
    in: { vertexIndex: d.builtin.vertexIndex },
    out: { pos: d.builtin.position, uv: d.vec2f },
  })`{
    var corners = array<vec2f, 3>(vec2f(-1.0, -1.0), vec2f(3.0, -1.0), vec2f(-1.0, 3.0));
    let xy = corners[in.vertexIndex];
    return Out(vec4f(xy, 0.0, 1.0), xy);
  }`

  const fragment = tgpu.fragmentFn({
    in: { uv: d.vec2f },
    out: d.vec4f,
  })`{
    let radius = length(in.uv);
    let ring = 0.15 + params.progress * 0.75;
    let band = smoothstep(0.09, 0.0, abs(radius - ring));
    let fade = (1.0 - params.progress) * params.activeFlag;
    let accepted = vec3f(0.184, 0.663, 0.627);
    let rejected = vec3f(0.906, 0.659, 0.294);
    let color = mix(rejected, accepted, params.accepted);
    let alpha = band * fade;
    return vec4f(color * alpha, alpha);
  }`.$uses({ params })

  const pipeline = root.createRenderPipeline({ vertex, fragment, targets: { format } })

  let destroyed = false
  return {
    render(state: PulseState) {
      if (destroyed) return
      paramsBuffer.write({
        progress: Math.min(Math.max(state.progress, 0), 1),
        accepted: state.accepted ? 1 : 0,
        activeFlag: state.active ? 1 : 0,
      })
      pipeline
        .withColorAttachment({
          view: context.getCurrentTexture().createView(),
          loadOp: 'clear',
          storeOp: 'store',
          clearValue: [0, 0, 0, 0],
        })
        .draw(3)
    },
    destroy() {
      if (destroyed) return
      destroyed = true
      context.unconfigure()
      root.destroy()
    },
  }
}
