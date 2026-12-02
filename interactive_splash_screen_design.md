# "Tap to Continue" Interactive Splash Screen Specification

## 1. Overview
This document outlines the design and R3F (React Three Fiber) implementation for an immersive entry screen. It combines a morphing, energy-like orb floating above an interactive, rippling water surface, framed by a glowing sunset ring. The core feature is **cursor-driven animation**, where the user's mouse movements directly manipulate the 3D environment, ending with a "Tap to Continue" transition to the main site.

## 2. Visual Composition (The Scene)

To merge both references cohesively, the scene will be structured as follows:
*   **Foreground/Center:** The morphing purple orb (Reference 2). It floats just above the water.
*   **Floor:** The reflective, dark water surface (Reference 1) that ripples based on cursor position.
*   **Background:** A dark purple twilight sky with a large, thin, glowing ring (Reference 1).
*   **UI Overlay:** A clean, minimalist HTML text overlay saying "Tap to Continue" or "Click to Enter".

## 3. Cursor-Driven Interaction Logic

To make the objects react to the cursor, we will use R3F's `useFrame` hook to capture the pointer coordinates (`state.pointer`) and smoothly interpolate (lerp) the values before passing them to our meshes and shaders.

### A. The Morphing Orb
*   **Geometry:** `<icosahedronGeometry args={[1, 64]} />` (High detail for smooth morphing).
*   **Material:** A custom `shaderMaterial`.
*   **Mouse Interaction:**
    *   **Rotation:** The orb subtly rotates to follow the cursor (e.g., `mesh.rotation.y = THREE.MathUtils.lerp(mesh.rotation.y, state.pointer.x * Math.PI, 0.05)`).
    *   **Distortion (Shader):** Pass the mouse speed or position as a uniform (`uMouseIntensity`) to the Vertex Shader. As the mouse moves faster, the noise frequency/amplitude in the shader increases, making the orb spike and morph more aggressively.

### B. The Interactive Water
*   **Geometry:** `<planeGeometry args={[100, 100, 128, 128]} />` rotated flat (`-Math.PI / 2`).
*   **Material:** `@react-three/drei`'s `<MeshReflectorMaterial>` or a custom GLSL shader.
*   **Mouse Interaction:**
    *   Raycast from the camera to the water plane to get the exact `Vector3` intersection point of the mouse.
    *   Pass this intersection point to the water shader as a uniform (`uMousePos`).
    *   In the fragment/vertex shader, calculate the distance from the current pixel to `uMousePos`. Use a sine wave function based on this distance to generate dynamic, propagating ripples exactly where the user is pointing.

## 4. Implementation Structure

```text
src/
├── components/
│   ├── SplashEntry.jsx        # Main wrapper component
│   ├── UIOverlay.jsx          # HTML "Tap to Continue" text
│   └── Canvas/
│       ├── SplashScene.jsx    # R3F Canvas setup
│       ├── InteractiveOrb.jsx # The purple orb with mouse tracking
│       ├── RippleWater.jsx    # The water plane with raycasted ripples
│       └── SunsetBackdrop.jsx # The glowing ring and background plane
├── shaders/
│   ├── orbMaterial.js         # Vertex (noise) + Fragment (wireframe/glow)
│   └── waterMaterial.js       # Vertex (ripples) + Fragment (reflection)
```

## 5. Transition Logic ("Tap to Continue")

The splash screen needs to seamlessly transition to your main home screen upon clicking.

1.  **State Management:** Use a lightweight state manager (like Zustand) or React Context to track a `hasEntered` boolean.
2.  **The Click Event:** Place an `onClick` handler on the full-screen HTML UI overlay.
3.  **The Animation (Outro):**
    *   When clicked, trigger a transition animation before unmounting.
    *   *Example 3D effect:* The camera flies rapidly forward *through* the glowing purple orb.
    *   *Example UI effect:* The screen fades to black or white over 1.5 seconds.
4.  **Routing:** Once the transition animation completes, unmount the `<SplashEntry>` component and mount your main website/app components.

## 6. Post-Processing
To achieve the vivid look in the references, wrap the R3F scene in an `<EffectComposer>`:
*   **Bloom:** Crucial for making the orb and the background ring glow intensely.
*   **Vignette:** Darkens the outer edges to focus the user's eye on the orb and the cursor interactions in the center.