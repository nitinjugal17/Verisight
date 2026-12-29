package com.nitinjugal.kycstack

import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.app.ActivityManager
import android.content.Context
import android.os.Build
import org.json.JSONObject
import org.opencv.core.Core
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.ConcurrentHashMap

class ModelRepository(private val context: Context) {
    val env: OrtEnvironment? = try {
        OrtEnvironment.getEnvironment()
    } catch (_: Throwable) {
        null
    }
    private val modelsDir = File(context.filesDir, "models").apply { mkdirs() }
    private val relearnFile = File(context.filesDir, "relearn_calibration.json")

    private val modelSpecs = listOf(
        Triple("det_10g.onnx", "SCRFD det_10g", "4-angle face & 5-pt detection"),
        Triple("2d106det.onnx", "Landmark 2D-106", "106-pt craniofacial mesh"),
        Triple("genderage.onnx", "Age & Gender", "Age-gap tolerance estimation"),
        Triple("adaface_ir50_webface4m.onnx", "AdaFace IR50", "Quality-adaptive recognition"),
        Triple("w600k_r50.onnx", "ArcFace w600k_r50", "Offline CompreFace dual-engine"),
        Triple("minifasnet_v2_80x80.onnx", "MiniFASNet v2", "Anti-spoof liveness check"),
        Triple("real_esrgan_x4.onnx", "Real-ESRGAN 4×", "De-pixelation & super-res"),
        Triple("GFPGANv1.4.onnx", "GFPGAN v1.4", "512px comparator clarity")
    )

    private val statusMap = ConcurrentHashMap<String, ModelRuntimeInfo>()

    @Volatile
    var onModelStatusChanged: ((List<ModelRuntimeInfo>) -> Unit)? = null

    init {
        val assetList = try {
            context.assets.list("models")?.toSet() ?: emptySet()
        } catch (_: Throwable) {
            emptySet()
        }
        for ((fileName, displayName, purpose) in modelSpecs) {
            val localFile = File(modelsDir, fileName)
            val exists = localFile.exists() || assetList.contains(fileName)
            val sizeMb = if (localFile.exists()) {
                localFile.length() / (1024f * 1024f)
            } else {
                try {
                    context.assets.openFd("models/$fileName").use { it.length / (1024f * 1024f) }
                } catch (_: Throwable) {
                    0f
                }
            }
            statusMap[fileName] = ModelRuntimeInfo(
                id = fileName.substringBefore('.'),
                fileName = fileName,
                displayName = displayName,
                purpose = purpose,
                sizeMb = (sizeMb * 10f).toInt() / 10f,
                isAvailable = exists,
                status = if (exists) ModelRunStatus.IDLE else ModelRunStatus.MISSING
            )
        }
    }

    fun getModelsSnapshot(): List<ModelRuntimeInfo> {
        return modelSpecs.mapNotNull { (f, _, _) -> statusMap[f] }
    }

    private fun updateModelStatus(fileName: String, status: ModelRunStatus, latencyMs: Long = -1L, incRun: Boolean = false) {
        statusMap.computeIfPresent(fileName) { _, cur ->
            cur.copy(
                status = status,
                lastLatencyMs = if (latencyMs >= 0L) latencyMs else cur.lastLatencyMs,
                runCount = if (incRun) cur.runCount + 1 else cur.runCount
            )
        }
        onModelStatusChanged?.invoke(getModelsSnapshot())
    }

    fun ensureModelFile(assetName: String): File {
        val outFile = File(modelsDir, assetName)
        if (outFile.exists() && outFile.length() > 1024L) {
            return outFile
        }
        context.assets.open("models/$assetName").use { input ->
            FileOutputStream(outFile).use { output ->
                val buf = ByteArray(1024 * 1024)
                while (true) {
                    val read = input.read(buf)
                    if (read <= 0) break
                    output.write(buf, 0, read)
                }
                output.flush()
            }
        }
        statusMap.computeIfPresent(assetName) { _, cur ->
            cur.copy(
                isAvailable = true,
                sizeMb = ((outFile.length() / (1024f * 1024f)) * 10f).toInt() / 10f
            )
        }
        return outFile
    }

    fun openSession(assetName: String, useNnapi: Boolean = false): OrtSession {
        updateModelStatus(assetName, ModelRunStatus.LOADING)
        return try {
            val file = ensureModelFile(assetName)
            val opts = OrtSession.SessionOptions().apply {
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.BASIC_OPT)
                setIntraOpNumThreads(4)
                if (useNnapi) {
                    try {
                        addNnapi()
                    } catch (_: Throwable) {
                    }
                }
            }
            val activeEnv = env ?: throw IllegalStateException("ONNX Runtime failed to initialize on this device ABI.")
            val session = activeEnv.createSession(file.absolutePath, opts)
            updateModelStatus(assetName, ModelRunStatus.RUNNING)
            session
        } catch (t: Throwable) {
            updateModelStatus(assetName, ModelRunStatus.ERROR)
            throw t
        }
    }

    fun markSessionComplete(assetName: String, elapsedMs: Long) {
        updateModelStatus(assetName, ModelRunStatus.READY, latencyMs = elapsedMs, incRun = true)
    }

    fun markSessionError(assetName: String) {
        updateModelStatus(assetName, ModelRunStatus.ERROR)
    }

    fun getRuntimeMemorySnapshot(): Pair<Pair<Int, Int>, Pair<Int, Int>> {
        val rt = Runtime.getRuntime()
        val heapUsedMb = ((rt.totalMemory() - rt.freeMemory()) / (1024L * 1024L)).toInt()
        val heapMaxMb = (rt.maxMemory() / (1024L * 1024L)).toInt()

        val am = context.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager
        val mi = ActivityManager.MemoryInfo()
        am.getMemoryInfo(mi)
        val availMb = (mi.availMem / (1024L * 1024L)).toInt()
        val totalMb = (mi.totalMem / (1024L * 1024L)).toInt()
        return (heapUsedMb to heapMaxMb) to (availMb to totalMb)
    }

    fun getOpenCvVersion(): String = try {
        Core.VERSION
    } catch (_: Throwable) {
        "4.10.0"
    }

    fun getOrtVersion(): String = try {
        env?.version ?: "Unavailable"
    } catch (_: Throwable) {
        "1.20.0"
    }

    fun getPrimaryAbi(): String = Build.SUPPORTED_ABIS.firstOrNull() ?: "arm64-v8a"

    fun reclaimMemory() {
        System.gc()
        Runtime.getRuntime().gc()
    }

    @Synchronized
    fun loadRelearnState(): RelearnState {
        if (!relearnFile.exists()) return RelearnState()
        return try {
            val obj = JSONObject(relearnFile.readText())
            RelearnState(
                confirmedSameCount = obj.optInt("confirmedSameCount", 0),
                confirmedDiffCount = obj.optInt("confirmedDiffCount", 0),
                adaBiasOffset = obj.optDouble("adaBiasOffset", 0.0).toFloat().coerceIn(-0.05f, 0.07f),
                zoneBiasOffset = obj.optDouble("zoneBiasOffset", 0.0).toFloat().coerceIn(-0.05f, 0.07f)
            )
        } catch (_: Throwable) {
            RelearnState()
        }
    }

    @Synchronized
    fun applyRelearnFeedback(label: String): RelearnState {
        val next = if (label == "RESET") {
            RelearnState()
        } else {
            val cur = loadRelearnState()
            if (label == "SAME_PERSON") {
                cur.copy(
                    confirmedSameCount = cur.confirmedSameCount + 1,
                    adaBiasOffset = (cur.adaBiasOffset + 0.015f).coerceIn(-0.05f, 0.07f),
                    zoneBiasOffset = (cur.zoneBiasOffset + 0.012f).coerceIn(-0.05f, 0.07f)
                )
            } else {
                cur.copy(
                    confirmedDiffCount = cur.confirmedDiffCount + 1,
                    adaBiasOffset = (cur.adaBiasOffset - 0.015f).coerceIn(-0.05f, 0.07f),
                    zoneBiasOffset = (cur.zoneBiasOffset - 0.012f).coerceIn(-0.05f, 0.07f)
                )
            }
        }
        val obj = JSONObject().apply {
            put("confirmedSameCount", next.confirmedSameCount)
            put("confirmedDiffCount", next.confirmedDiffCount)
            put("adaBiasOffset", next.adaBiasOffset.toDouble())
            put("zoneBiasOffset", next.zoneBiasOffset.toDouble())
        }
        relearnFile.writeText(obj.toString(2))
        return next
    }
}
