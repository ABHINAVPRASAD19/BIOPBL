# 3D Animated Background Design Specification

## 1. Overview
This document outlines the architecture and implementation strategy for a React Three Fiber (R3F) moving background. The visual target is a stylized, pulsing 3D humanoid figure with glowing topographical lines, set against a circular illuminated backdrop with film grain and ghosting effects.

## 2. Technology Stack
*   **Core Framework:** React.js
*   **3D Renderer:** `@react-three/fiber` (R3F)
*   **3D Helpers:** `@react-three/drei` (for loading models, environment, and camera controls)
*   **Post-Processing:** `@react-three/postprocessing` (for Bloom, Noise, and Glitch effects)
*   **Shading:** Custom GLSL (OpenGL Shading Language) within a `shaderMaterial`.

## 3. Core Visual Components & Implementation

### A. The 3D Humanoid Model
*   **Asset:** A low-to-medium poly humanoid base mesh (exported as `.gltf` or `.glb`).
*   **Implementation:** Use `@react-three/drei`'s `useGLTF` hook to load the model.

### B. Topographical Line Material (The Shader)
The purple contour lines moving across the body cannot be easily achieved with standard textures. They require a custom ShaderMaterial.
*   **Vertex Shader:** Standard vertex shader passing UVs and position data to the fragment shader.
*   **Fragment Shader:** 
    *   Use a repeating sine wave function based on the model's Y-axis (or spherical coordinates) to create the contour lines.
    *   Implement a **Fresnel Effect** (rim lighting) to make the edges of the 3D model glow purple, separating it from the background.
    *   Pass a `uTime` uniform from the R3F `useFrame` hook to make the lines animate and pulse over time.

### C. The Ghosting / Split Effect
In the reference, the figure occasionally splits into a double image (ghosting).
*   **Approach 1 (Post-processing - Recommended):** Use a `Glitch` or `ChromaticAberration` pass from `@react-three/postprocessing` tied to a sine wave or random timer to offset the RGB channels horizontally.
*   **Approach 2 (Duplicated Mesh):** Render a second identical mesh slightly behind the main one, offset its X position using `Math.sin(state.clock.elapsedTime)`, and give it a lower opacity.

### D. The Background
*   **Visual:** A bright white/purple circular glow in the center with heavy vignette (dark edges).
*   **Implementation:** 
    *   Place a simple `Plane` geometry far behind the 3D figure.
    *   Apply a basic shader or CSS radial gradient that is bright in the center and dark purple/black at the edges.
    *   Alternatively, you can handle this entirely in CSS by making the R3F `<Canvas>` background transparent (`alpha: true`) and placing a CSS `radial-gradient` `<div>` behind it.

### E. Post-Processing Effects
This is crucial for the "filmic" and glowing aesthetic. Wrap your scene in an `<EffectComposer>`:
1.  **Bloom:** Makes the purple lines and rim light physically glow. Set intensity high but threshold low to only affect the brightest purple pixels.
2.  **Noise/Grain:** Adds the static film grain visible across the whole image. Set a low opacity blend mode.
3.  **Vignette:** Darkens the corners to focus attention on the center figure.

## 4. Suggested Project Structure
```text
src/
├── components/
│   ├── CanvasContainer.jsx    # Main R3F Canvas wrapper
│   ├── BackgroundPlane.jsx    # The circular spotlight backdrop
│   ├── HumanFigure.jsx        # Loads the GLTF and applies the shader
│   └── PostProcessing.jsx     # EffectComposer with Bloom and Noise
├── shaders/
│   ├── TopoMaterial.js        # The custom shaderMaterial definition
│   ├── topo.vert              # GLSL vertex code
│   └── topo.frag              # GLSL fragment code (lines + fresnel)
├── assets/
│   └── human_base.glb         # The 3D model
└── App.jsx                    # Mounts the CanvasContainer securely in the background
```

## 5. Animation Logic (`useFrame`)
Use R3F's `useFrame` inside the `HumanFigure` component to drive the animation:
1.  **Slow Rotation:** `meshRef.current.rotation.y = Math.sin(state.clock.elapsedTime * 0.5) * 0.2;` (Creates the subtle left-to-right sway).
2.  **Breathing/Pulsing:** Update the `uTime` uniform of the shader so the topographical lines travel down the body.