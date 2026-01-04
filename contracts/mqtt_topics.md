# MQTT Topics (v1)

Namespace: `cosmo/<domain>/<event>`

## Vision publishes
- `cosmo/vision/face_identified`
  - When a person identity is confirmed (debounced/stable)
- `cosmo/vision/face_lost`
  - When no face track is seen for a timeout (optional in v1)

## Audio publishes
- `cosmo/audio/transcript`
  - Speech transcript (after wake phrase / VAD flow)

## Brain publishes
- `cosmo/audio/speech_say`
  - Request audio/TTS service to speak text

## Payload conventions
All messages SHOULD include:
- `ts` (UTC epoch seconds)
and SHOULD be JSON.
