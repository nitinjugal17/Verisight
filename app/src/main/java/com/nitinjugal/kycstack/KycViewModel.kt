package com.nitinjugal.kycstack

import android.app.Application
import android.graphics.Bitmap
import android.net.Uri
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.setValue
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.launch
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.opencv.android.OpenCVLoader
import org.opencv.core.Mat
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

class KycViewModel(application: Application) : AndroidViewModel(application) {
    private val repo = ModelRepository(application)
    private val detector = ScrfdDetector(repo)
    private val enhancer = ForensicEnhancer(repo)
    private val bioEngine = BiometricEngine(repo, enhancer)

    private var activeJob: Job? = null
    private val logBuffer = mutableListOf<String>()
    private val timeFmt = SimpleDateFormat("HH:mm:ss", Locale.US)

    var openCvReady by mutableStateOf(false)
        private set

    var startupReady by mutableStateOf(false)
        private set
    var startupProgress by mutableStateOf(0.15f)
        private set
    var startupStage by mutableStateOf("Initializing OpenCV & ONNX Runtime…")
        private set
    var startupError by mutableStateOf<String?>(null)
        private set

    var inputMode by mutableStateOf(AuditInputMode.SINGLE_COMBINED)
    var orderMode by mutableStateOf(OrderMode.AUTO_GRAPH)
    var resolutionOption by mutableStateOf(ResolutionOption.AUTO)
    var useNnapi by mutableStateOf(false)
    var enableGfpganViewer by mutableStateOf(true)

    var singleUri by mutableStateOf<Uri?>(null)
    var refUri by mutableStateOf<Uri?>(null)
    var probeUri by mutableStateOf<Uri?>(null)

    var singlePreviewBmp by mutableStateOf<Bitmap?>(null)
    var refPreviewBmp by mutableStateOf<Bitmap?>(null)
    var probePreviewBmp by mutableStateOf<Bitmap?>(null)

    var isBusy by mutableStateOf(false)
    var statusText by mutableStateOf("Offline Engine Ready (100% On-Device)")
    var errorText by mutableStateOf<String?>(null)

    var pickerFaces by mutableStateOf<List<PickerFaceItem>>(emptyList())
    var annotatedPreview by mutableStateOf<Bitmap?>(null)
    var masterFaceId by mutableStateOf("")
    var selectedFaceIds by mutableStateOf<Set<String>>(emptySet())
    var selectedRefFaceId by mutableStateOf("REF_1")
    var selectedProbeFaceId by mutableStateOf("PROBE_1")

    var auditResult by mutableStateOf<AuditResult?>(null)
    var activePairIndex by mutableStateOf(0)
    var selectedZoneKey by mutableStateOf("enhanced_full")
    var relearnState by mutableStateOf(repo.loadRelearnState())

    var telemetry by mutableStateOf(LiveRuntimeTelemetry())
        private set

    private var cachedSingleMat: Mat? = null
    private var cachedSingleFaces: List<FaceDetection> = emptyList()
    private var cachedSingleRot: Int = 0

    private var cachedRefMat: Mat? = null
    private var cachedRefFaces: List<FaceDetection> = emptyList()
    private var cachedProbeMat: Mat? = null
    private var cachedProbeFaces: List<FaceDetection> = emptyList()

    init {
        repo.onModelStatusChanged = { snapshot ->
            val runningName = snapshot.firstOrNull { it.status == ModelRunStatus.RUNNING || it.status == ModelRunStatus.LOADING }?.displayName ?: ""
            refreshTelemetry(models = snapshot, activeModelName = runningName)
        }
        runStartupSequence()
    }

    fun runStartupSequence() {
        startupError = null
        startupReady = false
        viewModelScope.launch {
            startupProgress = 0.25f
            startupStage = "Loading OpenCV ${repo.getOpenCvVersion()}…"
            delay(220)
            openCvReady = try {
                withContext(Dispatchers.IO) { OpenCVLoader.initLocal() }
            } catch (_: Throwable) {
                false
            }
            startupProgress = 0.58f
            startupStage = "Checking ONNX Runtime ${repo.getOrtVersion()}…"
            delay(220)
            val ortOk = repo.env != null
            startupProgress = 0.85f
            val availCount = repo.getModelsSnapshot().count { it.isAvailable }
            startupStage = "Scanned $availCount/8 FP32 models • ${repo.getPrimaryAbi()}"
            appendLog(
                "INIT",
                "OpenCV ${repo.getOpenCvVersion()} (${if (openCvReady) "OK" else "FAIL"}) • ORT ${repo.getOrtVersion()} (${if (ortOk) "OK" else "FAIL"}) • Models $availCount/8"
            )
            refreshTelemetry(activeStage = if (openCvReady) "READY" else "DEGRADED")
            if (!openCvReady) {
                errorText = "OpenCV native library unavailable on this device ABI (${repo.getPrimaryAbi()})."
                statusText = "Engine Degraded — OpenCV unavailable"
            } else if (availCount == 0) {
                statusText = "Ready • Add 8 .onnx models to assets/models/"
            } else {
                statusText = "Offline Engine Ready ($availCount/8 FP32 Models)"
            }
            delay(280)
            startupProgress = 1f
            startupStage = "VeriSight KYC Ready"
            delay(200)
            startupReady = true
        }
    }

    private fun appendLog(stage: String, message: String) {
        val ts = timeFmt.format(Date())
        synchronized(logBuffer) {
            logBuffer.add("[$ts] [$stage] $message")
            if (logBuffer.size > 100) {
                logBuffer.removeAt(0)
            }
        }
        refreshTelemetry(activeStage = stage)
    }

    fun refreshTelemetry(
        activeStage: String? = null,
        activeModelName: String? = null,
        elapsedMs: Long? = null,
        lastPipelineSteps: List<String>? = null,
        models: List<ModelRuntimeInfo>? = null
    ) {
        val (heapPair, sysRamPair) = repo.getRuntimeMemorySnapshot()
        val heapUsed = heapPair.first
        val heapMax = heapPair.second
        val availRam = sysRamPair.first
        val totalRam = sysRamPair.second
        val logsCopy = synchronized(logBuffer) { logBuffer.toList() }
        telemetry = telemetry.copy(
            openCvVersion = repo.getOpenCvVersion(),
            onnxRuntimeVersion = repo.getOrtVersion(),
            abi = repo.getPrimaryAbi(),
            appHeapUsedMb = heapUsed,
            appHeapMaxMb = heapMax,
            deviceRamAvailMb = availRam,
            deviceRamTotalMb = totalRam,
            executionProvider = if (useNnapi) "NNAPI + CPU Fallback" else "CPU + XNNPACK (4T)",
            nnapiEnabled = useNnapi,
            gfpganViewerEnabled = enableGfpganViewer,
            activeStage = activeStage ?: telemetry.activeStage,
            activeModelName = activeModelName ?: telemetry.activeModelName,
            elapsedMs = elapsedMs ?: telemetry.elapsedMs,
            lastPipelineSteps = lastPipelineSteps ?: telemetry.lastPipelineSteps,
            logs = logsCopy,
            models = models ?: repo.getModelsSnapshot()
        )
    }

    fun setSinglePhoto(uri: Uri) {
        cancelActiveJob()
        singleUri = uri
        errorText = null
        pickerFaces = emptyList()
        auditResult = null
        annotatedPreview = null
        masterFaceId = ""
        selectedFaceIds = emptySet()
        activePairIndex = 0
        cachedSingleMat?.release()
        cachedSingleMat = null
        cachedSingleFaces = emptyList()
        viewModelScope.launch(Dispatchers.IO) {
            singlePreviewBmp = enhancer.decodePreviewBitmap(getApplication(), uri)
        }
    }

    fun setRefPhoto(uri: Uri) {
        cancelActiveJob()
        refUri = uri
        errorText = null
        pickerFaces = emptyList()
        auditResult = null
        annotatedPreview = null
        selectedRefFaceId = "REF_1"
        activePairIndex = 0
        cachedRefMat?.release()
        cachedRefMat = null
        cachedRefFaces = emptyList()
        viewModelScope.launch(Dispatchers.IO) {
            refPreviewBmp = enhancer.decodePreviewBitmap(getApplication(), uri)
        }
    }

    fun setProbePhoto(uri: Uri) {
        cancelActiveJob()
        probeUri = uri
        errorText = null
        pickerFaces = emptyList()
        auditResult = null
        annotatedPreview = null
        selectedProbeFaceId = "PROBE_1"
        activePairIndex = 0
        cachedProbeMat?.release()
        cachedProbeMat = null
        cachedProbeFaces = emptyList()
        viewModelScope.launch(Dispatchers.IO) {
            probePreviewBmp = enhancer.decodePreviewBitmap(getApplication(), uri)
        }
    }

    fun swapDualMasterImages() {
        val tmpUri = refUri
        refUri = probeUri
        probeUri = tmpUri

        val tmpBmp = refPreviewBmp
        refPreviewBmp = probePreviewBmp
        probePreviewBmp = tmpBmp

        val tmpMat = cachedRefMat
        cachedRefMat = cachedProbeMat
        cachedProbeMat = tmpMat

        val tmpFaces = cachedRefFaces
        cachedRefFaces = cachedProbeFaces
        cachedProbeFaces = tmpFaces

        val oldRefIdx = selectedRefFaceId.substringAfter("REF_", "1")
        val oldProbeIdx = selectedProbeFaceId.substringAfter("PROBE_", "1")
        selectedRefFaceId = "REF_$oldProbeIdx"
        selectedProbeFaceId = "PROBE_$oldRefIdx"
        masterFaceId = selectedRefFaceId

        // Swap picker thumbnails/labels so UI stays in sync immediately
        if (pickerFaces.isNotEmpty()) {
            val swapped = pickerFaces.map { item ->
                if (item.sourceGroup == "REF") {
                    val idx = item.faceId.substringAfter("REF_", "1")
                    item.copy(faceId = "PROBE_$idx", sourceGroup = "PROBE")
                } else if (item.sourceGroup == "PROBE") {
                    val idx = item.faceId.substringAfter("PROBE_", "1")
                    item.copy(faceId = "REF_$idx", sourceGroup = "REF")
                } else {
                    item
                }
            }.sortedWith(compareBy({ if (it.sourceGroup == "REF") 0 else 1 }, { it.faceId }))
            pickerFaces = swapped
            selectedFaceIds = setOf(selectedRefFaceId, selectedProbeFaceId)
        }
        activePairIndex = 0

        appendLog("SWAP", "Swapped Reference ID ↔ Probe Selfie master images.")
        if (cachedRefMat != null && cachedProbeMat != null && cachedRefFaces.isNotEmpty() && cachedProbeFaces.isNotEmpty()) {
            annotatedPreview = bioEngine.renderDualAnnotatedMap(cachedRefMat!!, cachedRefFaces, cachedProbeMat!!, cachedProbeFaces)
            runComparison()
        }
    }

    fun resetSession() {
        activeJob?.cancel()
        activeJob = null
        isBusy = false
        releaseCachedMats()
        cachedSingleFaces = emptyList()
        cachedRefFaces = emptyList()
        cachedProbeFaces = emptyList()
        cachedSingleRot = 0
        singleUri = null
        refUri = null
        probeUri = null
        singlePreviewBmp = null
        refPreviewBmp = null
        probePreviewBmp = null
        pickerFaces = emptyList()
        annotatedPreview = null
        masterFaceId = ""
        selectedFaceIds = emptySet()
        selectedRefFaceId = "REF_1"
        selectedProbeFaceId = "PROBE_1"
        auditResult = null
        activePairIndex = 0
        selectedZoneKey = "enhanced_full"
        errorText = null
        statusText = "Offline Engine Ready (100% On-Device)"
        repo.reclaimMemory()
        appendLog("RESET", "Started new audit session & reclaimed RAM.")
        refreshTelemetry(activeStage = "READY", elapsedMs = 0L, lastPipelineSteps = emptyList())
    }

    fun toggleNnapi(enabled: Boolean) {
        useNnapi = enabled
        appendLog("CONFIG", "Execution provider set to ${if (enabled) "NNAPI + CPU" else "CPU + XNNPACK (4T)"}")
        refreshTelemetry()
    }

    fun toggleGfpganViewer(enabled: Boolean) {
        enableGfpganViewer = enabled
        appendLog("CONFIG", "GFPGAN v1.4 512px viewer clarity: ${if (enabled) "ON" else "OFF"}")
        refreshTelemetry()
    }

    fun manualReclaimRam() {
        repo.reclaimMemory()
        appendLog("MEMORY", "Forced GC & buffer reclamation.")
        refreshTelemetry()
    }

    fun cancelActiveJob() {
        activeJob?.cancel()
        activeJob = null
        isBusy = false
        statusText = "Cancelled by user."
        appendLog("CANCEL", "User cancelled active operation.")
    }

    fun identifyFaces() {
        val ctx = getApplication<Application>()
        if (inputMode == AuditInputMode.SINGLE_COMBINED && singleUri == null) {
            errorText = "Please select or capture a photo first."
            return
        }
        if (inputMode == AuditInputMode.DUAL_SEPARATE && (refUri == null || probeUri == null)) {
            errorText = "Please select both Reference ID and Probe Selfie photos."
            return
        }

        activeJob?.cancel()
        isBusy = true
        errorText = null
        statusText = "Step 1: Scanning photo(s) & cutting dossier faces..."
        val tStart = System.currentTimeMillis()
        appendLog("STEP_1", "Starting upright 4-angle face detection (${orderMode.label})...")

        activeJob = viewModelScope.launch {
            try {
                withContext(Dispatchers.Default) {
                    releaseCachedMats()
                    if (inputMode == AuditInputMode.SINGLE_COMBINED) {
                        val rawMat = enhancer.decodeUriUniversal(ctx, singleUri!!)
                        appendLog("DECODE", "Decoded image ${rawMat.cols()}×${rawMat.rows()} px (HEIC/PNG/JPG/WebP safe).")
                        val up = detector.detectUprightSmart(rawMat, minFaces = 2, findAllFaces = true, useNnapi = useNnapi)
                        rawMat.release()

                        val ordered = when (orderMode) {
                            OrderMode.LARGEST_IS_MASTER -> up.faces.sortedByDescending { (it.bbox[2] - it.bbox[0]) * (it.bbox[3] - it.bbox[1]) }
                            OrderMode.LEFT_TO_RIGHT -> up.faces.sortedWith(compareBy({ it.bbox[0] }, { it.bbox[1] }))
                            OrderMode.AUTO_GRAPH -> up.faces.sortedWith(compareBy({ (it.bbox[0] / 80f).toInt() }, { it.bbox[1] }))
                        }
                        cachedSingleMat = up.imageBgr
                        cachedSingleFaces = ordered
                        cachedSingleRot = up.appliedRotationDeg

                        val items = ordered.mapIndexed { idx, f ->
                            val fid = "FACE_${idx + 1}"
                            val thumb = enhancer.buildPickerThumbnail(up.imageBgr, f, ordered, resolutionOption)
                            val bw = (f.bbox[2] - f.bbox[0]).toInt()
                            val bh = (f.bbox[3] - f.bbox[1]).toInt()
                            PickerFaceItem(fid, "FACE", f, f.score, "${bw}×${bh}px", thumb)
                        }
                        val ann = bioEngine.renderAnnotatedMap(up.imageBgr, ordered)
                        val elapsed = System.currentTimeMillis() - tStart
                        appendLog("DETECT_OK", "Found ${items.size} face(s) in ${elapsed} ms (rot ${up.appliedRotationDeg}°).")
                        withContext(Dispatchers.Main) {
                            pickerFaces = items
                            annotatedPreview = ann
                            masterFaceId = if (orderMode == OrderMode.LARGEST_IS_MASTER) items.firstOrNull()?.faceId ?: "" else ""
                            selectedFaceIds = items.map { it.faceId }.toSet()
                            auditResult = null
                            statusText = "Found ${items.size} face(s). Pick Master or compare all pairs."
                            refreshTelemetry(activeStage = "READY", elapsedMs = elapsed)
                        }
                    } else {
                        val rRaw = enhancer.decodeUriUniversal(ctx, refUri!!)
                        val pRaw = enhancer.decodeUriUniversal(ctx, probeUri!!)
                        appendLog("DECODE", "Ref ${rRaw.cols()}×${rRaw.rows()} • Probe ${pRaw.cols()}×${pRaw.rows()} px.")
                        val rUp = detector.detectUprightSmart(rRaw, minFaces = 1, findAllFaces = true, useNnapi = useNnapi)
                        val pUp = detector.detectUprightSmart(pRaw, minFaces = 1, findAllFaces = true, useNnapi = useNnapi)
                        rRaw.release()
                        pRaw.release()

                        cachedRefMat = rUp.imageBgr
                        cachedRefFaces = rUp.faces
                        cachedProbeMat = pUp.imageBgr
                        cachedProbeFaces = pUp.faces

                        val list = mutableListOf<PickerFaceItem>()
                        rUp.faces.forEachIndexed { idx, f ->
                            val thumb = enhancer.buildPickerThumbnail(rUp.imageBgr, f, rUp.faces, resolutionOption)
                            list.add(PickerFaceItem("REF_${idx + 1}", "REF", f, f.score, "${(f.bbox[2] - f.bbox[0]).toInt()}×${(f.bbox[3] - f.bbox[1]).toInt()}px", thumb))
                        }
                        pUp.faces.forEachIndexed { idx, f ->
                            val thumb = enhancer.buildPickerThumbnail(pUp.imageBgr, f, pUp.faces, resolutionOption)
                            list.add(PickerFaceItem("PROBE_${idx + 1}", "PROBE", f, f.score, "${(f.bbox[2] - f.bbox[0]).toInt()}×${(f.bbox[3] - f.bbox[1]).toInt()}px", thumb))
                        }
                        val dualAnn = bioEngine.renderDualAnnotatedMap(rUp.imageBgr, rUp.faces, pUp.imageBgr, pUp.faces)
                        val elapsed = System.currentTimeMillis() - tStart
                        appendLog("DETECT_OK", "Ref: ${rUp.faces.size}, Probe: ${pUp.faces.size} face(s) (${elapsed} ms).")
                        withContext(Dispatchers.Main) {
                            pickerFaces = list
                            annotatedPreview = dualAnn
                            selectedRefFaceId = "REF_1"
                            selectedProbeFaceId = "PROBE_1"
                            masterFaceId = "REF_1"
                            selectedFaceIds = listOfNotNull(
                                rUp.faces.firstOrNull()?.let { "REF_1" },
                                pUp.faces.firstOrNull()?.let { "PROBE_1" }
                            ).toSet()
                            auditResult = null
                            activePairIndex = 0
                            statusText = "Ready: ${rUp.faces.size} Ref & ${pUp.faces.size} Probe face(s)."
                            refreshTelemetry(activeStage = "READY", elapsedMs = elapsed)
                        }
                    }
                }
            } catch (t: Throwable) {
                if (t is kotlinx.coroutines.CancellationException) return@launch
                errorText = "Detection error: ${t.message}"
                statusText = "Failed"
                appendLog("ERROR", t.message ?: "Unknown detection error")
            } finally {
                isBusy = false
                repo.reclaimMemory()
                refreshTelemetry(activeStage = "IDLE")
            }
        }
    }

    fun runComparison() {
        activeJob?.cancel()
        isBusy = true
        errorText = null
        statusText = "Running AdaFace + ArcFace + Liveness + 29 Checks..."
        val tStart = System.currentTimeMillis()

        activeJob = viewModelScope.launch {
            try {
                val res = withContext(Dispatchers.Default) {
                    if (inputMode == AuditInputMode.SINGLE_COMBINED) {
                        val m = cachedSingleMat ?: throw IllegalStateException("Identify faces first.")
                        bioEngine.runAudit(
                            imgA = m,
                            facesA = cachedSingleFaces,
                            appliedRot = cachedSingleRot,
                            masterFaceId = masterFaceId,
                            selectedIds = selectedFaceIds,
                            orderMode = orderMode,
                            resolutionOption = resolutionOption,
                            isDual = false,
                            useNnapi = useNnapi,
                            enableGfpganViewer = enableGfpganViewer,
                            onStageLog = { st, msg -> appendLog(st, msg) }
                        )
                    } else {
                        val r = cachedRefMat ?: throw IllegalStateException("Identify faces first.")
                        val p = cachedProbeMat ?: throw IllegalStateException("Identify faces first.")
                        bioEngine.runAudit(
                            imgA = r,
                            facesA = cachedRefFaces,
                            imgB = p,
                            facesB = cachedProbeFaces,
                            masterFaceId = selectedRefFaceId,
                            selectedRefFaceId = selectedRefFaceId,
                            selectedProbeFaceId = selectedProbeFaceId,
                            orderMode = orderMode,
                            resolutionOption = resolutionOption,
                            isDual = true,
                            useNnapi = useNnapi,
                            enableGfpganViewer = enableGfpganViewer,
                            onStageLog = { st, msg -> appendLog(st, msg) }
                        )
                    }
                }
                auditResult = res
                activePairIndex = 0
                selectedZoneKey = "enhanced_full"
                val allSteps = res.profiles.flatMap { it.enhancementSteps }.distinct()
                statusText = "Complete: ${res.decision} (${res.matchPct}% in ${res.processingMs} ms)"
                refreshTelemetry(
                    activeStage = "READY",
                    elapsedMs = System.currentTimeMillis() - tStart,
                    lastPipelineSteps = allSteps
                )
            } catch (t: Throwable) {
                if (t is kotlinx.coroutines.CancellationException) return@launch
                errorText = "Comparison error: ${t.message}"
                statusText = "Failed"
                appendLog("ERROR", t.message ?: "Unknown comparison error")
            } finally {
                isBusy = false
                repo.reclaimMemory()
                refreshTelemetry()
            }
        }
    }

    fun selectMasterFace(fid: String) {
        if (inputMode == AuditInputMode.DUAL_SEPARATE) {
            if (fid.startsWith("REF_")) {
                selectedRefFaceId = fid
                masterFaceId = fid
            } else if (fid.startsWith("PROBE_")) {
                selectedProbeFaceId = fid
            }
            selectedFaceIds = setOf(selectedRefFaceId, selectedProbeFaceId)
            appendLog("DUAL_SELECT", "Selected pair: $selectedRefFaceId ↔ $selectedProbeFaceId")
            return
        }
        masterFaceId = if (masterFaceId == fid && orderMode == OrderMode.AUTO_GRAPH) {
            ""
        } else {
            fid
        }
        selectedFaceIds = selectedFaceIds + fid
        appendLog("MASTER", "Master face set to: ${masterFaceId.ifBlank { "All-Pairs Graph" }}")
    }

    fun reinforceAndRecheck(label: String) {
        relearnState = repo.applyRelearnFeedback(label)
        appendLog("RELEARN", "Feedback '$label' applied -> +${relearnState.confirmedSameCount}/-${relearnState.confirmedDiffCount} (bias ${relearnState.adaBiasOffset})")
        if (auditResult != null) {
            runComparison()
        }
    }

    fun toggleFaceSelection(fid: String) {
        if (fid == masterFaceId) return
        selectedFaceIds = if (selectedFaceIds.contains(fid)) selectedFaceIds - fid else selectedFaceIds + fid
    }

    private fun releaseCachedMats() {
        cachedSingleMat?.release()
        cachedSingleMat = null
        cachedRefMat?.release()
        cachedRefMat = null
        cachedProbeMat?.release()
        cachedProbeMat = null
    }

    override fun onCleared() {
        super.onCleared()
        activeJob?.cancel()
        releaseCachedMats()
    }
}
