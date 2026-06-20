using UnityEngine;
using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Threading;
using System;
using System.Collections;
using System.Collections.Generic;

[RequireComponent(typeof(TrailRenderer))]
public class GhostController : MonoBehaviour
{
    [Header("Network Settings")]
    public int listenPort = 5005;
    
    [Header("Visual Options")]
    public Color normalColor = Color.blue;
    public Color ghostColor = Color.cyan;
    
    [Header("Ghost Mode Visuals")]
    public Color ghostTrailColour = new Color(0.0f, 1.0f, 0.85f, 1.0f);
    public Material ghostDroneMaterial;
    public Renderer droneBodyRenderer;
    public Light droneSpotLight;
    public ParticleSystem gpsLostParticles;

    [Header("Rotor References")]
    public Transform[] droneRotors;

    private UdpClient udpClient;
    private Thread listenerThread;
    private bool isListening = false;
    
    // Concurrent access variables
    private readonly object stateLock = new object();
    private DronePacket latestPacket;
    private bool hasNewData = false;
    
    private TrailRenderer trailRenderer;
    private bool wasGhostMode = false;
    private bool missionComplete = false;
    private float playbackSpeed = 1f;

    private float   currentYaw      = 0f;   // current heading in degrees
    private float   targetYaw       = 0f;   // desired heading in degrees
    private float   currentTilt     = 0f;   // current forward tilt
    private Vector3 lastPosition    = Vector3.zero;
    private bool    positionInit    = false;
    private Vector3 targetPosition = Vector3.zero;
    private bool    hasTarget      = false;
    private const float DRONE_SPEED = 15f;  // adjust if too fast/slow

    // ═══════════════════════════════════════════════════════════════
    //  PACKET STRUCTURE — matches udp_sender.py JSON exactly
    // ═══════════════════════════════════════════════════════════════

    [System.Serializable]
    private class DronePacket
    {
        // 15-state EKF vector
        public float px, py, pz;
        public float vx, vy, vz;
        public float qw, qx, qy, qz;
        public float bax, bay, baz;
        public float bgx, bgy, bgz;

        // Navigation state
        public bool is_ghost;
        public float gps_signal;

        // Target position (Python 0-100 coords)
        public float target_x;
        public float target_y;
        public float target_z;

        // IMU drift position
        public float imu_x;
        public float imu_y;

        // Simulation progress
        public int frame;
        public int total_frames;
        public bool mission_done;

        // Coordinate mapping
        public float scale_x;
        public float scale_y;
        public float offset_x;
        public float offset_z;
    }

    // ═══════════════════════════════════════════════════════════════
    //  COORDINATE CONVERSION
    // ═══════════════════════════════════════════════════════════════

    /// <summary>
    /// Converts Python simulation coordinates to Unity world space.
    /// px (Python X, 0-100) → Unity X (scaled + offset)
    /// py (Python Y, 0-100) → Unity Z (depth axis, scaled + offset)
    /// pz (Python altitude)  → Unity Y (up axis, direct)
    /// </summary>
    private Vector3 PythonToUnity(float px, float py, float pz, DronePacket pkt)
    {
        float ux = px * pkt.scale_x + pkt.offset_x;
        float uy = pz;                                // altitude → Unity Y
        float uz = py * pkt.scale_y + pkt.offset_z;
        return new Vector3(ux, uy, uz);
    }

    // ═══════════════════════════════════════════════════════════════
    //  LIFECYCLE
    // ═══════════════════════════════════════════════════════════════

    void Start()
    {
        trailRenderer = GetComponent<TrailRenderer>();
        trailRenderer.startColor = normalColor;
        trailRenderer.endColor = new Color(normalColor.r, normalColor.g, normalColor.b, 0f);
        
        // Set initial light color to match normal mode
        if (droneSpotLight != null)
            droneSpotLight.color = normalColor;

        StartListening();
    }

    private void StartListening()
    {
        isListening = true;
        listenerThread = new Thread(new ThreadStart(ReceiveData));
        listenerThread.IsBackground = true;
        listenerThread.Start();
        Debug.Log("[GhostController] UDP Listener started on port " + listenPort);
    }

    // ═══════════════════════════════════════════════════════════════
    //  UDP RECEIVER THREAD
    // ═══════════════════════════════════════════════════════════════

    private void ReceiveData()
    {
        try
        {
            udpClient = new UdpClient(listenPort);
            IPEndPoint anyIP = new IPEndPoint(IPAddress.Any, 0);

            while (isListening)
            {
                byte[] data = udpClient.Receive(ref anyIP);
                string text = Encoding.UTF8.GetString(data);
                
                try
                {
                    DronePacket packet = JsonUtility.FromJson<DronePacket>(text);
                    
                    lock (stateLock)
                    {
                        latestPacket = packet;
                        hasNewData = true;
                    }
                }
                catch (Exception e)
                {
                    Debug.LogWarning("[GhostController] Failed to parse UDP data: " + e.Message);
                }
            }
        }
        catch (SocketException e)
        {
            if (isListening)
                Debug.LogError("[GhostController] Socket Exception: " + e.Message);
        }
        finally
        {
            if (udpClient != null)
                udpClient.Close();
        }
    }

    // ═══════════════════════════════════════════════════════════════
    //  MAIN UPDATE LOOP
    // ═══════════════════════════════════════════════════════════════

    private void UpdateRotation()
    {
        // ── Step 1: Compute heading from actual movement ──────────────
        // Use real movement delta — not velocity from packet.
        // This is stable because it comes from actual position change.

        if (positionInit)
        {
            Vector3 moveDelta = transform.position - lastPosition;
            float   horzSpeed = new Vector3(moveDelta.x, 0f, moveDelta.z).magnitude;

            if (horzSpeed > 0.005f)  // only update heading if actually moving
            {
                // Compute desired yaw from movement direction
                float desiredYaw = Mathf.Atan2(moveDelta.x, moveDelta.z)
                                   * Mathf.Rad2Deg;

                // Smooth yaw — use MoveTowardsAngle to avoid 360→0 flip
                targetYaw = desiredYaw;
                currentYaw = Mathf.MoveTowardsAngle(
                    currentYaw, targetYaw, Time.deltaTime * 120f);
                    // 120 degrees/sec turn rate — realistic for a drone

                // ── Step 2: Forward tilt based on speed ───────────────
                // Only tilt during cruise altitude, not takeoff/landing
                float alt          = transform.position.y;
                bool  isCruising   = alt > 80f;
                float desiredTilt  = isCruising
                    ? Mathf.Clamp(horzSpeed * 80f, 0f, 15f)
                    : 0f;

                currentTilt = Mathf.Lerp(
                    currentTilt, desiredTilt, Time.deltaTime * 4f);
            }
            else
            {
                // Hovering — level out tilt smoothly
                currentTilt = Mathf.Lerp(currentTilt, 0f, Time.deltaTime * 3f);
            }
        }

        lastPosition = transform.position;
        positionInit = true;

        // ── Step 3: Apply rotation — yaw only, then tilt ─────────────
        // Build rotation from Euler angles — NO LookRotation, NO cross products
        // This is the stable approach — Euler angles cannot flip 180 degrees

        Quaternion yawRotation  = Quaternion.Euler(0f, currentYaw, 0f);
        Quaternion tiltRotation = Quaternion.Euler(currentTilt, 0f, 0f);
        transform.rotation      = yawRotation * tiltRotation;
    }

    void Update()
    {
        DronePacket pkt = null;
        lock (stateLock)
        {
            if (hasNewData) { pkt = latestPacket; hasNewData = false; }
        }
        if (pkt != null) ApplyPacket(pkt);

        // MoveTowards: moves at constant speed, stops exactly at target
        // Cannot overshoot. Cannot retreat. No oscillation possible.
        if (hasTarget)
        {
            transform.position = Vector3.MoveTowards(
                transform.position,
                targetPosition,
                DRONE_SPEED * Time.deltaTime
            );
        }

        UpdateRotation();
        AnimateRotors();
    }

    // ═══════════════════════════════════════════════════════════════
    //  APPLY INCOMING PACKET
    // ═══════════════════════════════════════════════════════════════

    private void ApplyPacket(DronePacket pkt)
    {
        targetPosition = PythonToUnity(pkt.px, pkt.py, pkt.pz, pkt);
        hasTarget = true;

        if (pkt.is_ghost && !wasGhostMode)
        {
            wasGhostMode = true;
            TriggerGpsLoss();
        }
        if (pkt.mission_done && !missionComplete)
        {
            missionComplete = true;
            StartCoroutine(LandingSequence());
        }
    }

    // ═══════════════════════════════════════════════════════════════
    //  GPS LOSS EVENT
    // ═══════════════════════════════════════════════════════════════

    private void TriggerGpsLoss()
    {
        // Switch trail colour from blue to cyan
        if (trailRenderer != null)
        {
            trailRenderer.startColor = ghostTrailColour;
            trailRenderer.endColor = new Color(
                ghostTrailColour.r, ghostTrailColour.g,
                ghostTrailColour.b, 0f);
        }

        // Switch drone material
        if (droneBodyRenderer != null && ghostDroneMaterial != null)
            droneBodyRenderer.material = ghostDroneMaterial;

        // Switch drone light to cyan
        if (droneSpotLight != null)
            droneSpotLight.color = new Color(0.0f, 1.0f, 0.85f);

        // Fire particle burst at current drone position
        if (gpsLostParticles != null)
        {
            gpsLostParticles.transform.position = transform.position;
            gpsLostParticles.Play();
        }

        Debug.Log($"[GhostController] GPS LOST at altitude {transform.position.y:F1}m — Ghost activated.");
    }

    // ═══════════════════════════════════════════════════════════════
    //  LANDING SEQUENCE
    // ═══════════════════════════════════════════════════════════════

    private IEnumerator LandingSequence()
    {
        // Slow rotors as drone descends — Python controls position,
        // Unity just shows the visual slowing effect
        float t = 0f;
        while (t < 1f)
        {
            t += Time.deltaTime / 2.0f;  // 2 second slowdown
            // Rotor speed is handled by Python altitude data
            // Just wait for the descent to complete visually
            yield return null;
        }

        // Show success — change trail colour to green
        if (trailRenderer != null)
        {
            trailRenderer.startColor = new Color(0.0f, 1.0f, 0.4f, 1.0f);
            trailRenderer.endColor   = new Color(0.0f, 1.0f, 0.4f, 0.0f);
        }

        // Change drone light to green
        if (droneSpotLight != null)
            droneSpotLight.color = new Color(0.0f, 1.0f, 0.3f);

        Debug.Log("[GhostController] MISSION COMPLETE — drone landed at target.");
    }

    // ═══════════════════════════════════════════════════════════════
    //  ROTOR ANIMATION
    // ═══════════════════════════════════════════════════════════════

    private void AnimateRotors()
    {
        if (droneRotors == null || droneRotors.Length == 0)
            return;

        // Get current altitude from drone position
        float currentAltitude = transform.position.y;
        float rotorSpeed;

        if (currentAltitude < 2.0f && missionComplete)
            rotorSpeed = 0.0f;           // landed — rotors stop
        else if (currentAltitude < 5.0f)
            rotorSpeed = 1.5f;           // slow — near ground
        else
            rotorSpeed = 4.5f;           // full speed — in flight

        // Spin all rotors
        foreach (Transform rotor in droneRotors)
        {
            if (rotor != null)
            {
                rotor.Rotate(Vector3.up, rotorSpeed * playbackSpeed
                             * Time.deltaTime * 360f);
            }
        }
    }

    // ═══════════════════════════════════════════════════════════════
    //  CLEANUP
    // ═══════════════════════════════════════════════════════════════

    void OnApplicationQuit()
    {
        isListening = false;
        if (udpClient != null)
            udpClient.Close();
        if (listenerThread != null && listenerThread.IsAlive)
            listenerThread.Join(500);
    }
}
