import React, { useRef, useState, useMemo } from 'react';
import { Canvas, useFrame } from '@react-three/fiber';
import { OrbitControls, Float, Sphere, Text } from '@react-three/drei';
import * as THREE from 'three';

/**
 * ProceduralDeformedTumor
 * Procedurally generates an irregular organic tumor geometry based on exact dimensions
 * using vertex displacement noise, and scales according to the treatment progress slider.
 */
function ProceduralDeformedTumor({ 
  dimensions = { width_cm: 2.5, height_cm: 1.5, depth_cm: 1.8 },
  position = [-0.8, -0.6, 0.2],
  timelineProgress = 0, // 0 (Baseline) to 1 (Complete Remission)
  isUntreated = false,
  color = "#ef4444"
}) {
  const meshRef = useRef();

  // Calculate dynamic scale factor based on timeline
  // Treatment: shrinks down to 10% (fibrotic scar)
  // Untreated: grows up to 180%
  const scaleMultiplier = useMemo(() => {
    if (isUntreated) {
      return 1.0 + timelineProgress * 0.85; // expands up to +85%
    } else {
      // Volumetric cubic shrinkage formula
      return Math.max(0.08, 1.0 - timelineProgress * 0.88);
    }
  }, [timelineProgress, isUntreated]);

  // Compute base dimensions relative to the 3.2-unit adult organ canvas
  const baseScale = useMemo(() => {
    const organUnitHeight = 3.2; // Represents ~20cm adult organ
    const adultOrganCm = 20.0;
    const sx = Math.max(0.12, (dimensions.width_cm / adultOrganCm) * organUnitHeight);
    const sy = Math.max(0.12, (dimensions.height_cm / adultOrganCm) * organUnitHeight);
    const sz = Math.max(0.12, (dimensions.depth_cm / adultOrganCm) * organUnitHeight);
    return [sx, sy, sz];
  }, [dimensions]);

  // Procedural bumpy/spiculated tumor geometry with perturbed vertex normals
  const tumorGeometry = useMemo(() => {
    const geom = new THREE.IcosahedronGeometry(1.0, 4);
    const pos = geom.attributes.position;
    const vec = new THREE.Vector3();

    for (let i = 0; i < pos.count; i++) {
      vec.fromBufferAttribute(pos, i);
      // High-frequency pseudo-organic noise
      const noise =
        Math.sin(vec.x * 5.2 + vec.y * 3.1) * 0.12 +
        Math.cos(vec.y * 6.3 + vec.z * 4.2) * 0.08 +
        Math.sin(vec.z * 7.1 + vec.x * 2.4) * 0.06;
      vec.multiplyScalar(1.0 + noise);
      pos.setXYZ(i, vec.x, vec.y, vec.z);
    }
    geom.computeVertexNormals();
    return geom;
  }, []);

  // Subtle breathing/pulse animation
  useFrame((state) => {
    if (meshRef.current) {
      const t = state.clock.getElapsedTime();
      const pulse = 1.0 + Math.sin(t * 2.5) * 0.02;
      meshRef.current.scale.set(
        baseScale[0] * scaleMultiplier * pulse,
        baseScale[1] * scaleMultiplier * pulse,
        baseScale[2] * scaleMultiplier * pulse
      );
    }
  });

  return (
    <group position={position}>
      <mesh ref={meshRef} geometry={tumorGeometry}>
        <meshPhysicalMaterial
          color={isUntreated ? "#b91c1c" : color}
          emissive={isUntreated ? "#7f1d1d" : "#991b1b"}
          emissiveIntensity={0.4}
          roughness={0.65}
          metalness={0.1}
          clearcoat={0.3}
          clearcoatRoughness={0.4}
        />
      </mesh>

      {/* Target Marker Ring */}
      <mesh rotation={[Math.PI / 2, 0, 0]}>
        <ringGeometry args={[baseScale[0] * 1.3, baseScale[0] * 1.35, 32]} />
        <meshBasicMaterial color="#00e5ff" side={THREE.DoubleSide} transparent opacity={0.6} />
      </mesh>
    </group>
  );
}

/**
 * GenericTranslucentOrgan
 * Procedurally generates a translucent stylized organ (e.g. Dual-lobe Lungs, Mammary Contour, or Brain)
 * with clinical glassmorphism and internal anatomical ribbing/wireframe.
 */
/**
 * GenericTranslucentOrgan
 * Procedurally generates realistic clinical anatomical organs matching diagnostic radiological models
 * with electric-cyan X-ray translucent Fresnel material, ringed corrugated trachea, and bronchial tree.
 */
function GenericTranslucentOrgan({ organ = "lung" }) {
  const organRef = useRef();

  // Procedurally sculpt realistic anatomical lung lobes with apex dome, diaphragmatic base, and cardiac notch
  const leftLungGeometry = useMemo(() => {
    const geom = new THREE.SphereGeometry(1.0, 48, 48);
    const pos = geom.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      let x = v.x, y = v.y, z = v.z;
      const vy = (y + 1.0) / 2.0;
      if (vy > 0.45) {
        const h = (vy - 0.45) / 0.55;
        const taper = Math.sqrt(Math.max(0.04, 1.0 - Math.pow(h, 1.75)));
        x *= (taper * 0.72 + 0.28);
        z *= (taper * 0.72 + 0.28);
        x += 0.08 * Math.pow(h, 2.0);
      }
      if (vy < 0.35) {
        const b = (0.35 - vy) / 0.35;
        const rXZ = Math.sqrt(x * x + z * z);
        y += Math.max(0, 1.0 - rXZ * 1.15) * b * 0.58;
        if (rXZ > 0.55) y -= b * 0.2;
      }
      y *= 1.25; x *= 0.88; z *= 0.95;
      // Cardiac Notch
      if (y > -0.55 && y < 0.35 && x > -0.4 && z > -0.15) {
        const dy = 1.0 - Math.abs(y + 0.1) / 0.45;
        const notch = Math.max(0, dy) * Math.max(0, z + 0.15) * Math.max(0, x + 0.4) * 1.65;
        x -= notch * 0.42; z -= notch * 0.38;
      }
      pos.setXYZ(i, x, y, z);
    }
    geom.computeVertexNormals();
    return geom;
  }, []);

  const rightLungGeometry = useMemo(() => {
    const geom = new THREE.SphereGeometry(1.0, 48, 48);
    const pos = geom.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i < pos.count; i++) {
      v.fromBufferAttribute(pos, i);
      let x = v.x, y = v.y, z = v.z;
      const vy = (y + 1.0) / 2.0;
      if (vy > 0.45) {
        const h = (vy - 0.45) / 0.55;
        const taper = Math.sqrt(Math.max(0.04, 1.0 - Math.pow(h, 1.75)));
        x *= (taper * 0.72 + 0.28);
        z *= (taper * 0.72 + 0.28);
        x -= 0.08 * Math.pow(h, 2.0);
      }
      if (vy < 0.35) {
        const b = (0.35 - vy) / 0.35;
        const rXZ = Math.sqrt(x * x + z * z);
        y += Math.max(0, 1.0 - rXZ * 1.15) * b * 0.58;
        if (rXZ > 0.55) y -= b * 0.2;
      }
      y *= 1.18; x *= 1.08; z *= 1.02;
      pos.setXYZ(i, x, y, z);
    }
    geom.computeVertexNormals();
    return geom;
  }, []);

  // Corrugated Cartilaginous Trachea
  const tracheaGeometry = useMemo(() => {
    const geom = new THREE.CylinderGeometry(0.18, 0.18, 1.8, 32, 60);
    const p = geom.attributes.position;
    const v = new THREE.Vector3();
    for (let i = 0; i < p.count; i++) {
      v.fromBufferAttribute(p, i);
      const ringWave = Math.sin(v.y * 36.0);
      const bulge = 1.0 + ringWave * 0.15;
      p.setXYZ(i, v.x * bulge, v.y, v.z * bulge);
    }
    geom.computeVertexNormals();
    return geom;
  }, []);

  return (
    <group ref={organRef}>
      {organ === "lung" && (
        <group>
          {/* Anatomical Left Lung */}
          <mesh geometry={leftLungGeometry} position={[-0.95, -0.15, 0]} rotation={[0, 0, -0.04]}>
            <meshPhysicalMaterial
              color="#0077b6"
              emissive="#00b4d8"
              emissiveIntensity={0.25}
              transparent
              opacity={0.35}
              roughness={0.15}
              transmission={0.7}
              depthWrite={false}
              side={THREE.DoubleSide}
            />
          </mesh>

          {/* Anatomical Right Lung */}
          <mesh geometry={rightLungGeometry} position={[0.95, -0.18, 0]} rotation={[0, 0, 0.04]}>
            <meshPhysicalMaterial
              color="#0077b6"
              emissive="#00b4d8"
              emissiveIntensity={0.25}
              transparent
              opacity={0.35}
              roughness={0.15}
              transmission={0.7}
              depthWrite={false}
              side={THREE.DoubleSide}
            />
          </mesh>

          {/* Corrugated Ringed Trachea */}
          <mesh geometry={tracheaGeometry} position={[0, 1.55, 0]}>
            <meshPhysicalMaterial
              color="#00b4d8"
              emissive="#0077b6"
              emissiveIntensity={0.65}
              transparent
              opacity={0.88}
              roughness={0.2}
            />
          </mesh>
        </group>
      )}

      {organ === "breast" && (
        <group>
          <mesh position={[0, 0, 0]} rotation={[Math.PI / 2, 0, 0]} scale={[1.4, 1.2, 1.5]}>
            <coneGeometry args={[1.3, 2.0, 32]} />
            <meshPhysicalMaterial
              color="#f472b6"
              transparent
              opacity={0.28}
              roughness={0.2}
              transmission={0.7}
              thickness={0.8}
              depthWrite={false}
            />
          </mesh>
        </group>
      )}

      {organ === "brain" && (
        <group>
          <mesh position={[-0.7, 0, 0]} scale={[0.8, 1.1, 1.2]}>
            <sphereGeometry args={[1, 32, 32]} />
            <meshPhysicalMaterial color="#c084fc" transparent opacity={0.28} roughness={0.3} transmission={0.6} />
          </mesh>
          <mesh position={[0.7, 0, 0]} scale={[0.8, 1.1, 1.2]}>
            <sphereGeometry args={[1, 32, 32]} />
            <meshPhysicalMaterial color="#c084fc" transparent opacity={0.28} roughness={0.3} transmission={0.6} />
          </mesh>
        </group>
      )}
    </group>
  );
}

/**
 * JargonTranslator3D (Main Component)
 * Accepts hardcoded or API-extracted clinical dimensions, renders the 3D scene,
 * and provides the interactive Treatment Timeline simulation slider.
 */
export default function JargonTranslator3D({
  extractedData = {
    organ: "lung",
    organ_display: "Lungs (Pulmonary System)",
    anomaly_type: "Invasive Carcinoma",
    dimensions: {
      raw: "2.5 cm x 1.5 cm",
      width_cm: 2.5,
      height_cm: 1.5,
      depth_cm: 1.8,
      volume_cm3: 3.53,
      physical_comparison: "Grape or 25-cent coin"
    },
    procedural_3d: {
      position: [-1.6, -1.6, 0.3],
      irregularity: 0.55,
      glow_color: "#ef4444"
    }
  }
}) {
  const [sliderVal, setSliderVal] = useState(0); // 0 to 100
  const [isUntreated, setIsUntreated] = useState(false);

  const progress = sliderVal / 100;
  const currentVolume = useMemo(() => {
    const baseVol = extractedData.dimensions.volume_cm3 || 3.53;
    if (isUntreated) {
      return (baseVol * (1.0 + progress * 1.8)).toFixed(2);
    } else {
      const volMultiplier = Math.pow(Math.max(0.1, 1.0 - progress * 0.88), 3);
      return (baseVol * volMultiplier).toFixed(2);
    }
  }, [progress, isUntreated, extractedData]);

  return (
    <div className="w-full max-w-5xl mx-auto rounded-3xl p-6 bg-slate-900/90 text-white border border-violet-500/30 shadow-2xl">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 mb-6 pb-4 border-b border-white/10">
        <div>
          <span className="text-xs uppercase font-extrabold tracking-widest text-cyan-400">
            3D Jargon Translator Engine
          </span>
          <h2 className="text-2xl font-bold mt-1">
            {extractedData.anomaly_type} ({extractedData.dimensions.raw})
          </h2>
          <p className="text-xs text-slate-400 mt-0.5">
            Procedurally mapped to {extractedData.organ_display} • Physical reference: {extractedData.dimensions.physical_comparison}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <button
            onClick={() => setIsUntreated(false)}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold transition-all ${
              !isUntreated ? 'bg-cyan-500 text-slate-950 font-bold' : 'bg-white/10 text-slate-300'
            }`}
          >
            Therapeutic Response
          </button>
          <button
            onClick={() => setIsUntreated(true)}
            className={`px-3 py-1.5 rounded-xl text-xs font-semibold transition-all ${
              isUntreated ? 'bg-rose-500 text-white font-bold' : 'bg-white/10 text-slate-300'
            }`}
          >
            Untreated Progression
          </button>
        </div>
      </div>

      {/* 3D Canvas Viewport */}
      <div className="w-full h-[460px] rounded-2xl bg-black/50 relative overflow-hidden border border-white/10">
        <Canvas camera={{ position: [0, 0, 5.5], fov: 45 }}>
          <ambientLight intensity={0.7} color="#e0f2fe" />
          <directionalLight position={[6, 8, 5]} intensity={1.5} color="#ffffff" />
          <directionalLight position={[-6, -4, -4]} intensity={0.8} color="#38bdf8" />
          <pointLight position={[0, 4, -4]} intensity={1.2} color="#a855f7" />

          {/* Translucent Organ */}
          <GenericTranslucentOrgan organ={extractedData.organ} />

          {/* Procedural Tumor Mesh */}
          <ProceduralDeformedTumor
            dimensions={extractedData.dimensions}
            position={extractedData.procedural_3d.position}
            timelineProgress={progress}
            isUntreated={isUntreated}
            color={extractedData.procedural_3d.glow_color}
          />

          <OrbitControls enableDamping dampingFactor={0.05} minDistance={2.5} maxDistance={9} />
        </Canvas>

        {/* Viewport Floating HUD */}
        <div className="absolute top-4 left-4 p-3 rounded-xl bg-slate-950/80 backdrop-blur-md border border-white/15 text-xs space-y-1">
          <div className="text-slate-400">Target Region: <span className="text-white font-bold">{extractedData.organ_display}</span></div>
          <div className="text-slate-400">Current Simulated Volume: <span className="text-cyan-300 font-bold">{currentVolume} cm³</span></div>
          <div className="text-slate-400">Status: <span className={isUntreated ? "text-rose-400 font-bold" : "text-emerald-400 font-bold"}>
            {isUntreated ? "Untreated Growth Simulation" : (sliderVal === 100 ? "Pathologic Remission" : "Active Therapy")}
          </span></div>
        </div>
      </div>

      {/* Interactive Treatment Timeline Slider */}
      <div className="mt-6 p-5 rounded-2xl bg-white/[0.04] border border-white/10 space-y-3">
        <div className="flex justify-between items-center text-xs">
          <span className="font-bold text-slate-300">
            <i className="fa-solid fa-clock-rotate-left mr-1.5 text-cyan-400"></i>
            Treatment / Prognosis Timeline Scrubbing
          </span>
          <span className="font-mono text-cyan-300 bg-cyan-950/60 px-2.5 py-1 rounded-lg border border-cyan-500/30">
            {sliderVal}% {isUntreated ? "Progression" : "Shrinkage"}
          </span>
        </div>

        <input
          type="range"
          min="0"
          max="100"
          value={sliderVal}
          onChange={(e) => setSliderVal(Number(e.target.value))}
          className="w-full h-2 bg-slate-700 rounded-lg appearance-none cursor-pointer accent-cyan-400"
        />

        <div className="flex justify-between text-[11px] text-slate-400">
          <span>Day 0 (Baseline)</span>
          <span>Week 4 (Cycle 1)</span>
          <span>Week 8 (Cycle 3)</span>
          <span>Week 12 (Cycle 5)</span>
          <span>Week 16 (Remission)</span>
        </div>
      </div>
    </div>
  );
}
