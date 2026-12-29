package com.nitinjugal.kycstack

import android.graphics.Bitmap

enum class AuditInputMode {
    SINGLE_COMBINED,
    DUAL_SEPARATE
}

enum class OrderMode(val apiValue: String, val label: String) {
    AUTO_GRAPH("auto_graph", "All-Pairs Graph"),
    LEFT_TO_RIGHT("left_to_right", "Left → Right"),
    LARGEST_IS_MASTER("largest_is_selfie", "Largest = Master")
}

enum class ResolutionOption(val value: String, val label: String) {
    AUTO("auto", "Auto — Smart"),
    SKIP("skip", "Native (Skip SR)"),
    PX_240("240", "240px"),
    PX_360("360", "360px"),
    PX_460("460", "460px"),
    PX_640("640", "640px")
}

enum class ModelRunStatus {
    IDLE,
    LOADING,
    RUNNING,
    READY,
    MISSING,
    ERROR
}

data class ModelRuntimeInfo(
    val id: String,
    val fileName: String,
    val displayName: String,
    val purpose: String,
    val sizeMb: Float,
    val isAvailable: Boolean,
    val status: ModelRunStatus = ModelRunStatus.IDLE,
    val lastLatencyMs: Long = 0L,
    val runCount: Int = 0
)

data class LiveRuntimeTelemetry(
    val openCvVersion: String = "4.10.0",
    val onnxRuntimeVersion: String = "1.20.0",
    val abi: String = "arm64-v8a",
    val appHeapUsedMb: Int = 0,
    val appHeapMaxMb: Int = 0,
    val deviceRamAvailMb: Int = 0,
    val deviceRamTotalMb: Int = 0,
    val executionProvider: String = "CPU + XNNPACK",
    val nnapiEnabled: Boolean = false,
    val gfpganViewerEnabled: Boolean = true,
    val activeStage: String = "IDLE",
    val activeModelName: String = "",
    val elapsedMs: Long = 0L,
    val lastPipelineSteps: List<String> = emptyList(),
    val logs: List<String> = emptyList(),
    val models: List<ModelRuntimeInfo> = emptyList()
)

data class FaceDetection(
    val bbox: FloatArray, // [x1, y1, x2, y2]
    val score: Float,
    val kps5: Array<FloatArray>, // 5 x [x, y]
    var pts106: Array<FloatArray>? = null,
    var estimatedAge: Int = 30,
    var estimatedGender: String = "Unknown"
)

data class PickerFaceItem(
    val faceId: String,
    val sourceGroup: String,
    val detection: FaceDetection,
    val confidence: Float,
    val boxPixels: String,
    val thumbnail: Bitmap
)

data class ZoneComparison(
    val zoneKey: String,
    val zoneName: String,
    val plainName: String,
    val status: String, // "VARIANCE" or "MATCH"
    val agreementPct: Float,
    val observation: String,
    val inspectHint: String,
    val detail: String
)

data class DiscrepancyPointer(
    val zoneKey: String,
    val feature: String,
    val agreementPct: Float,
    val inspectHint: String
)

data class FaceProfileData(
    val faceId: String,
    val role: String,
    val detection: FaceDetection,
    val rawCrop: Bitmap,
    val enhancedCrop: Bitmap,
    val viewerEnhanced512: Bitmap,
    val zoneZooms: Map<String, Bitmap>,
    val adaEmbedding: FloatArray,
    val arcEmbedding: FloatArray,
    val liveProbability: Float,
    val isLive: Boolean,
    val blurScore: Float,
    val occlusionFlags: List<String>,
    val enhancementSteps: List<String>,
    val fiswgMetrics: Map<String, Float>,
    val zoneLbps: Map<String, FloatArray>
)

data class PairComparisonResult(
    val faceAId: String,
    val faceBId: String,
    val decisionLabel: String, // "STRONG_MATCH", "BORDERLINE_REVIEW", "IDENTITY_MISMATCH"
    val fusedScore: Float,
    val matchPct: Float,
    val adaCosine: Float,
    val arcCosine: Float,
    val matchedZones: Int,
    val totalZones: Int,
    val ageGapYears: Int,
    val ageInvariantMatch: Boolean,
    val boneScorePct: Float,
    val zonesVarianceFirst: List<ZoneComparison>,
    val discrepancyPointers: List<DiscrepancyPointer>,
    val strongestMatches: List<String>,
    val simpleGist: String
)

data class AuditResult(
    val decision: String, // "APPROVED", "MANUAL_REVIEW", "REJECTED"
    val headline: String,
    val explanation: String,
    val bulletTakeaways: List<String>,
    val unifiedScore: Float,
    val matchPct: Float,
    val appliedRotationDeg: Int,
    val processingMs: Long,
    val orderModeLabel: String,
    val totalFacesDetected: Int,
    val totalPairsEvaluated: Int,
    val annotatedMap: Bitmap?,
    val profiles: List<FaceProfileData>,
    val pairs: List<PairComparisonResult>,
    val reasons: List<String>,
    val rawJson: String
)

data class RelearnState(
    val confirmedSameCount: Int = 0,
    val confirmedDiffCount: Int = 0,
    val adaBiasOffset: Float = 0f,
    val zoneBiasOffset: Float = 0f
)
