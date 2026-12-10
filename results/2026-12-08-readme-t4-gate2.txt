Phase 2 gate (cuda)
  PASS  nodes.targets_proxied
  PASS  nodes.model_node_skipped
  PASS  nodes.kjnodes_grow_mask_matches_golden
  PASS  nodes.kjnodes_image_concat_matches_golden
  PASS  nodes.controlnet_aux_canny_matches_golden
  PASS  nodes.vhs_video_roundtrip_matches_golden
  PASS  crash.crash_reported
  PASS  crash.works_after_restart
  PASS  crash.comfyui_alive
  PASS  sandbox.every_worker_restricted
  PASS  api.same_outputs
  PASS  api.packs_isolated
  sandbox: landlock abi 0, namespace True, applied ['namespace-user']
  overhead GrowMaskWithBlur 64px                  {'inprocess_ms': 2.4, 'isolated_ms': 4.338, 'overhead_ms': 1.938, 'overhead_pct': 80.8}
  overhead ImageConcanate 64px                    {'inprocess_ms': 0.612, 'isolated_ms': 2.249, 'overhead_ms': 1.637, 'overhead_pct': 267.5}
  overhead CannyEdgePreprocessor 64px             {'inprocess_ms': 0.986, 'isolated_ms': 2.464, 'overhead_ms': 1.478, 'overhead_pct': 149.9}
  overhead VHS_VideoCombine(8 frames) 64px        {'inprocess_ms': 31.501, 'isolated_ms': 24.496, 'overhead_ms': -7.005, 'overhead_pct': -22.2}
  overhead GrowMaskWithBlur 512px                 {'inprocess_ms': 11.816, 'isolated_ms': 11.188, 'overhead_ms': -0.628, 'overhead_pct': -5.3}
  overhead ImageConcanate 512px                   {'inprocess_ms': 3.163, 'isolated_ms': 12.03, 'overhead_ms': 8.867, 'overhead_pct': 280.3}
  overhead CannyEdgePreprocessor 512px            {'inprocess_ms': 18.673, 'isolated_ms': 17.699, 'overhead_ms': -0.974, 'overhead_pct': -5.2}
  overhead VHS_VideoCombine(8 frames) 512px       {'inprocess_ms': 192.316, 'isolated_ms': 278.887, 'overhead_ms': 86.571, 'overhead_pct': 45.0}
gate: PASS
saved results/2026-12-08-readme-t4-gate2.json
