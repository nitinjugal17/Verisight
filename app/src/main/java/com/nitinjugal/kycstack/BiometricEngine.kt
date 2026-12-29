package com.nitinjugal.kycstack

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import android.graphics.Bitmap
import org.json.JSONArray
import org.json.JSONObject
import org.opencv.calib3d.Calib3d
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt
import kotlin.math.sqrt

class BiometricEngine(
    private val repo: ModelRepository,
    private val enhancer: ForensicEnhancer
) {
    private val arcfaceRefPts = arrayOf(
        Point(38.2946, 51.6963),
        Point(73.5318, 51.5014),
        Point(56.0252, 71.7366),
        Point(41.5493, 92.3655),
        Point(70.7299, 92.2041)
    )

    fun normCrop112(imgBgr: Mat, kps5: Array<FloatArray>): Mat {
        val srcPts = MatOfPoint2f(*Array(5) { i -> Point(kps5[i][0].toDouble(), kps5[i][1].toDouble()) })
        val dstPts = MatOfPoint2f(*arcfaceRefPts)
        val affine = Calib3d.estimateAffinePartial2D(srcPts, dstPts)
        srcPts.release()
        dstPts.release()
        val aligned = Mat()
        if (!affine.empty()) {
            Imgproc.warpAffine(imgBgr, aligned, affine, Size(112.0, 112.0), Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0))
            affine.release()
        } else {
            Imgproc.resize(imgBgr, aligned, Size(112.0, 112.0))
        }
        return aligned
    }

    fun runAudit(
        imgA: Mat,
        facesA: List<FaceDetection>,
        imgB: Mat? = null,
        facesB: List<FaceDetection>? = null,
        appliedRot: Int = 0,
        masterFaceId: String = "",
        selectedIds: Set<String> = emptySet(),
        selectedRefFaceId: String = "REF_1",
        selectedProbeFaceId: String = "PROBE_1",
        orderMode: OrderMode = OrderMode.AUTO_GRAPH,
        resolutionOption: ResolutionOption = ResolutionOption.AUTO,
        isDual: Boolean = false,
        useNnapi: Boolean = false,
        enableGfpganViewer: Boolean = true,
        onStageLog: (stage: String, message: String) -> Unit = { _, _ -> }
    ): AuditResult {
        val t0 = System.currentTimeMillis()
        val items = mutableListOf<Triple<String, Mat, FaceDetection>>()
        val allFacesMap = mutableMapOf<String, List<FaceDetection>>()

        if (isDual && imgB != null && facesB != null && facesA.isNotEmpty() && facesB.isNotEmpty()) {
            val rIdx = (selectedRefFaceId.substringAfter("REF_", "1").toIntOrNull() ?: 1) - 1
            val pIdx = (selectedProbeFaceId.substringAfter("PROBE_", "1").toIntOrNull() ?: 1) - 1
            val safeR = rIdx.coerceIn(0, facesA.lastIndex)
            val safeP = pIdx.coerceIn(0, facesB.lastIndex)
            val rId = "REF_${safeR + 1}"
            val pId = "PROBE_${safeP + 1}"
            items.add(Triple(rId, imgA, facesA[safeR]))
            items.add(Triple(pId, imgB, facesB[safeP]))
            allFacesMap[rId] = facesA
            allFacesMap[pId] = facesB
        } else {
            facesA.forEachIndexed { idx, f ->
                val fid = "FACE_${idx + 1}"
                if (selectedIds.isEmpty() || selectedIds.contains(fid)) {
                    items.add(Triple(fid, imgA, f))
                    allFacesMap[fid] = facesA
                }
            }
        }

        if (items.size < 2) {
            return AuditResult(
                decision = "REJECTED",
                headline = "Fewer Than 2 Faces Selected",
                explanation = "Please select at least 2 faces to compare.",
                bulletTakeaways = listOf("Faces selected: ${items.size} (minimum 2 required)"),
                unifiedScore = 0f,
                matchPct = 0f,
                appliedRotationDeg = appliedRot,
                processingMs = System.currentTimeMillis() - t0,
                orderModeLabel = orderMode.label,
                totalFacesDetected = if (isDual) (facesA.size + (facesB?.size ?: 0)) else facesA.size,
                totalPairsEvaluated = 0,
                annotatedMap = null,
                profiles = emptyList(),
                pairs = emptyList(),
                reasons = listOf("INSUFFICIENT_FACES"),
                rawJson = "{}"
            )
        }

        // 1. Align 112x112 crops & run AdaFace + ArcFace + Liveness sequentially
        onStageLog("ALIGN", "Aligning ${items.size} face(s) to 5-point canonical 112×112 template...")
        val alignedList = items.map { (_, img, face) -> normCrop112(img, face.kps5) }

        onStageLog("ADAFACE", "Running AdaFace IR50 (quality-adaptive + flipped TTA)...")
        val adaEmbs = runAdaFaceBatch(alignedList, useNnapi = useNnapi)

        onStageLog("ARCFACE", "Running offline ArcFace w600k_r50 (CompreFace dual-engine)...")
        val arcEmbs = runArcFaceBatch(alignedList, useNnapi = useNnapi)

        val alignedEdgeVectors = alignedList.map { computeLbpAndEdgeFromMat(it, includeSobel = true) }
        val cheekLabMeans = alignedList.map { computeCheekLabMean(it) }
        alignedList.forEach { it.release() }

        onStageLog("LIVENESS", "Running MiniFASNet v2 anti-spoof advisory check...")
        val livenessScores = runLivenessBatch(items, useNnapi = useNnapi)

        // 2. Build Dossier-Cut Crops, 512px Viewer Crops, All Zone Zooms, Occlusion Flags & 29-check Metrics
        val profiles = items.mapIndexed { idx, (fid, srcImg, face) ->
            onStageLog("ENHANCE", "Dossier-cutting & enhancing $fid (${resolutionOption.label})...")
            val bundle = enhancer.buildCropBundle(
                srcImg,
                face,
                allFacesMap[fid],
                resolutionOption,
                enableGfpganViewer = enableGfpganViewer
            )
            val zoneZooms = extractAllZoneZooms(srcImg, face)
            val lbps = mutableMapOf<String, FloatArray>()
            zoneZooms.filterKeys { it != "landmark_mesh" && it != "ears_pair" }.forEach { (k, bmp) ->
                lbps[k] = computeLbpAndEdgeFromBitmap(bmp)
            }
            lbps["aligned_edge"] = alignedEdgeVectors[idx]
            val metrics = computeFiswg29Metrics(face, cheekLabMeans[idx])
            val occFlags = analyzeOcclusionAndPose(srcImg, face, metrics)
            bundle.enhancedMatBgr.release()

            val (liveProb, isLive) = livenessScores[idx]
            val role = if (fid == masterFaceId || (masterFaceId.isBlank() && idx == 0)) "MASTER_REFERENCE" else "CANDIDATE_FACE"

            FaceProfileData(
                faceId = fid,
                role = role,
                detection = face,
                rawCrop = bundle.rawCrop,
                enhancedCrop = bundle.enhancedCrop,
                viewerEnhanced512 = bundle.viewer512,
                zoneZooms = zoneZooms,
                adaEmbedding = adaEmbs[idx],
                arcEmbedding = arcEmbs[idx],
                liveProbability = liveProb,
                isLive = isLive,
                blurScore = bundle.blurScore,
                occlusionFlags = occFlags,
                enhancementSteps = bundle.steps,
                fiswgMetrics = metrics,
                zoneLbps = lbps
            )
        }

        // 3. Evaluate Pairs (anchored on masterFaceId when set; otherwise all-pairs identity graph)
        onStageLog("COMPARE", "Evaluating dual-engine biometrics & all 29 FISWG forensic checks...")
        val relearn = repo.loadRelearnState()
        val pairList = mutableListOf<PairComparisonResult>()
        val explicitMaster = profiles.firstOrNull { it.faceId == masterFaceId }

        if (explicitMaster != null) {
            for (other in profiles) {
                if (other.faceId == explicitMaster.faceId) continue
                pairList.add(evaluatePair29(explicitMaster, other, relearn))
            }
        } else {
            for (i in profiles.indices) {
                for (j in i + 1 until profiles.size) {
                    pairList.add(evaluatePair29(profiles[i], profiles[j], relearn))
                }
            }
        }

        val minFused = pairList.minOfOrNull { it.fusedScore } ?: 0f
        val meanFused = if (pairList.isNotEmpty()) pairList.map { it.fusedScore }.average().toFloat() else 0f
        val unifiedScore = (0.70f * minFused + 0.30f * meanFused)
        val unifiedPct = (((unifiedScore - 0.15f) / (0.75f - 0.15f)) * 100f).coerceIn(0f, 100f)

        val allApproved = pairList.all { it.decisionLabel == "STRONG_MATCH" }
        val anyRejected = pairList.any { it.decisionLabel == "IDENTITY_MISMATCH" }

        val decision = when {
            allApproved -> "APPROVED"
            anyRejected -> "REJECTED"
            else -> "MANUAL_REVIEW"
        }
        val reasons = when (decision) {
            "APPROVED" -> listOf("ALL_FACES_VERIFIED_SAME_INDIVIDUAL")
            "REJECTED" -> listOf("MULTI_FACE_IDENTITY_MISMATCH")
            else -> listOf("BORDERLINE_SIMILARITY_REQUIRES_VISUAL_CONFIRMATION")
        }
        val roundedPct = (unifiedPct * 100f).roundToInt() / 100f
        val headline = when (decision) {
            "APPROVED" -> "Verified Same Person (${roundedPct}%)"
            "REJECTED" -> "Identity Mismatch (${roundedPct}%)"
            else -> "Visual Check Recommended (${roundedPct}%)"
        }
        val firstPair = pairList.firstOrNull()
        val explanation = firstPair?.simpleGist ?: ""
        val bullets = buildList {
            add("Evaluated ${pairList.size} pair(s) across ${profiles.size} selected face(s) in ${orderMode.label} mode.")
            firstPair?.let {
                add("AdaFace IR50 cosine: ${it.adaCosine} | Offline ArcFace cosine: ${it.arcCosine}")
                add("FISWG checks matched: ${it.matchedZones}/${it.totalZones} | Bone-anchored agreement: ${it.boneScorePct}%")
                if (it.ageGapYears >= 8) {
                    add("Age gap detected (~${it.ageGapYears} yrs) — age-invariant bone tolerance applied.")
                }
            }
            if (relearn.confirmedSameCount + relearn.confirmedDiffCount > 0) {
                add("Active re-learn calibration: +${relearn.confirmedSameCount}/-${relearn.confirmedDiffCount} (bias ${relearn.adaBiasOffset})")
            }
        }

        val annotated = if (isDual && imgB != null && facesB != null) {
            renderDualAnnotatedMap(imgA, facesA, imgB, facesB)
        } else {
            renderAnnotatedMap(imgA, facesA)
        }
        val elapsedMs = System.currentTimeMillis() - t0
        val rawJson = buildAuditJsonString(decision, unifiedScore, roundedPct, appliedRot, elapsedMs, orderMode.label, profiles, pairList, relearn)
        onStageLog("DONE", "Audit finished: $decision ($roundedPct% in ${elapsedMs} ms)")

        return AuditResult(
            decision = decision,
            headline = headline,
            explanation = explanation,
            bulletTakeaways = bullets,
            unifiedScore = (unifiedScore * 10000f).roundToInt() / 10000f,
            matchPct = roundedPct,
            appliedRotationDeg = appliedRot,
            processingMs = elapsedMs,
            orderModeLabel = orderMode.label,
            totalFacesDetected = if (isDual) (facesA.size + (facesB?.size ?: 0)) else facesA.size,
            totalPairsEvaluated = pairList.size,
            annotatedMap = annotated,
            profiles = profiles,
            pairs = pairList,
            reasons = reasons,
            rawJson = rawJson
        )
    }

    private fun runAdaFaceBatch(aligned112: List<Mat>, useNnapi: Boolean): List<FloatArray> {
        val t = System.currentTimeMillis()
        val sess = repo.openSession("adaface_ir50_webface4m.onnx", useNnapi = useNnapi)
        return try {
            val inName = sess.inputNames.first()
            aligned112.map { mat ->
                val emb1 = embedSingle(sess, inName, mat, isRgb = false)
                val flipped = Mat()
                Core.flip(mat, flipped, 1)
                val emb2 = embedSingle(sess, inName, flipped, isRgb = false)
                flipped.release()
                l2Normalize(FloatArray(emb1.size) { i -> (emb1[i] + emb2[i]) * 0.5f })
            }
        } finally {
            sess.close()
            repo.markSessionComplete("adaface_ir50_webface4m.onnx", System.currentTimeMillis() - t)
        }
    }

    private fun runArcFaceBatch(aligned112: List<Mat>, useNnapi: Boolean): List<FloatArray> {
        val t = System.currentTimeMillis()
        val sess = repo.openSession("w600k_r50.onnx", useNnapi = useNnapi)
        return try {
            val inName = sess.inputNames.first()
            aligned112.map { mat ->
                val emb1 = embedSingle(sess, inName, mat, isRgb = true)
                val flipped = Mat()
                Core.flip(mat, flipped, 1)
                val emb2 = embedSingle(sess, inName, flipped, isRgb = true)
                flipped.release()
                l2Normalize(FloatArray(emb1.size) { i -> (emb1[i] + emb2[i]) * 0.5f })
            }
        } finally {
            sess.close()
            repo.markSessionComplete("w600k_r50.onnx", System.currentTimeMillis() - t)
        }
    }

    private fun embedSingle(sess: OrtSession, inName: String, bgrMat: Mat, isRgb: Boolean): FloatArray {
        val work = if (isRgb) {
            val r = Mat()
            Imgproc.cvtColor(bgrMat, r, Imgproc.COLOR_BGR2RGB)
            r
        } else bgrMat
        val blob = ScrfdDetector.matToNchwFloat(work, mean = 127.5f, std = 127.5f)
        if (isRgb) work.release()

        val tensor = OnnxTensor.createTensor(repo.env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 112, 112))
        val out = sess.run(mapOf(inName to tensor))
        @Suppress("UNCHECKED_CAST")
        val raw = (out[0].value as Array<FloatArray>)[0]
        tensor.close()
        out.close()
        return l2Normalize(raw)
    }

    private fun runLivenessBatch(items: List<Triple<String, Mat, FaceDetection>>, useNnapi: Boolean): List<Pair<Float, Boolean>> {
        val t = System.currentTimeMillis()
        val sess = repo.openSession("minifasnet_v2_80x80.onnx", useNnapi = useNnapi)
        return try {
            val inName = sess.inputNames.first()
            items.map { (_, img, face) ->
                val bw = max(1f, face.bbox[2] - face.bbox[0])
                val bh = max(1f, face.bbox[3] - face.bbox[1])
                val cx = face.bbox[0] + bw / 2f
                val cy = face.bbox[1] + bh / 2f
                val span = max(bw, bh) * 2.7f
                val patch = enhancer.extractCenteredPaddedPatch(img, cx, cy, span, span, Scalar(0.0, 0.0, 0.0))
                val crop = Mat()
                Imgproc.resize(patch, crop, Size(80.0, 80.0))
                patch.release()
                val blob = ScrfdDetector.matToNchwFloat(crop, mean = 0f, std = 1f)
                crop.release()
                val tensor = OnnxTensor.createTensor(repo.env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 80, 80))
                val out = sess.run(mapOf(inName to tensor))
                @Suppress("UNCHECKED_CAST")
                val logits = (out[0].value as Array<FloatArray>)[0]
                tensor.close()
                out.close()
                val mx = logits.maxOrNull() ?: 0f
                val exps = FloatArray(logits.size) { i -> exp((logits[i] - mx).toDouble()).toFloat() }
                val sum = exps.sum() + 1e-6f
                val realProb = exps[1] / sum
                realProb to (realProb >= 0.70f)
            }
        } finally {
            sess.close()
            repo.markSessionComplete("minifasnet_v2_80x80.onnx", System.currentTimeMillis() - t)
        }
    }

    private fun extractAllZoneZooms(srcImg: Mat, face: FaceDetection): Map<String, Bitmap> {
        val map = mutableMapOf<String, Bitmap>()
        val bw = max(1f, face.bbox[2] - face.bbox[0])
        val bh = max(1f, face.bbox[3] - face.bbox[1])
        val eyeMidX = (face.kps5[0][0] + face.kps5[1][0]) * 0.5f
        val eyeMidY = (face.kps5[0][1] + face.kps5[1][1]) * 0.5f
        val eyeDist = hypot((face.kps5[1][0] - face.kps5[0][0]).toDouble(), (face.kps5[1][1] - face.kps5[0][1]).toDouble()).toFloat() + 1f
        val mouthMidX = (face.kps5[3][0] + face.kps5[4][0]) * 0.5f
        val mouthMidY = (face.kps5[3][1] + face.kps5[4][1]) * 0.5f
        val mouthW = hypot((face.kps5[4][0] - face.kps5[3][0]).toDouble(), (face.kps5[4][1] - face.kps5[3][1]).toDouble()).toFloat() + 1f

        fun cropZoneMat(cx: Float, cy: Float, cw: Float, ch: Float, ow: Int, oh: Int): Mat {
            val p = enhancer.extractCenteredPaddedPatch(srcImg, cx, cy, cw, ch)
            val up = Mat()
            Imgproc.resize(p, up, Size(ow.toDouble(), oh.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
            p.release()
            return up
        }

        fun cropZone(cx: Float, cy: Float, cw: Float, ch: Float, ow: Int = 280, oh: Int = 220): Bitmap {
            val m = cropZoneMat(cx, cy, cw, ch, ow, oh)
            val bmp = enhancer.matToBitmap(m)
            m.release()
            return bmp
        }

        map["eyes"] = cropZone(eyeMidX, eyeMidY, eyeDist * 2.35f, eyeDist * 1.25f, 340, 200)
        map["nose"] = cropZone(face.kps5[2][0], (eyeMidY + face.kps5[2][1]) * 0.5f, eyeDist * 1.35f, eyeDist * 1.35f, 260, 260)
        map["lips"] = cropZone(mouthMidX, mouthMidY, mouthW * 1.85f, mouthW * 1.35f, 300, 210)
        map["philtrum"] = cropZone(mouthMidX, (face.kps5[2][1] + mouthMidY) * 0.5f, mouthW * 1.2f, eyeDist * 0.85f, 220, 180)

        val lEarMat = cropZoneMat(face.bbox[0] - bw * 0.08f, (eyeMidY + face.kps5[2][1]) * 0.5f, bw * 0.48f, bh * 0.62f, 200, 260)
        val rEarMat = cropZoneMat(face.bbox[2] + bw * 0.08f, (eyeMidY + face.kps5[2][1]) * 0.5f, bw * 0.48f, bh * 0.62f, 200, 260)
        map["left_ear"] = enhancer.matToBitmap(lEarMat)
        map["right_ear"] = enhancer.matToBitmap(rEarMat)

        val earsPairMat = Mat()
        Core.hconcat(listOf(lEarMat, rEarMat), earsPairMat)
        lEarMat.release()
        rEarMat.release()
        map["ears_pair"] = enhancer.matToBitmap(earsPairMat)
        earsPairMat.release()

        map["left_cheek"] = cropZone(face.bbox[0] + bw * 0.22f, face.kps5[2][1], bw * 0.44f, bh * 0.34f, 240, 200)
        map["right_cheek"] = cropZone(face.bbox[2] - bw * 0.22f, face.kps5[2][1], bw * 0.44f, bh * 0.34f, 240, 200)
        map["forehead"] = cropZone(eyeMidX, face.bbox[1] + bh * 0.14f, bw * 0.90f, bh * 0.38f, 320, 180)
        map["jaw_chin"] = cropZone(mouthMidX, face.bbox[3] - bh * 0.10f, bw * 0.88f, bh * 0.42f, 320, 200)

        // 106-point Landmark Mesh Overlay
        val meshSpan = max(bw, bh) * 1.65f
        val mcx = face.bbox[0] + bw * 0.5f
        val mcy = face.bbox[1] + bh * 0.46f
        val meshPatch = enhancer.extractCenteredPaddedPatch(srcImg, mcx, mcy, meshSpan, meshSpan)
        val scale = 360.0 / max(1, meshPatch.cols()).toDouble()
        val meshUp = Mat()
        Imgproc.resize(meshPatch, meshUp, Size(360.0, 360.0), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
        meshPatch.release()
        val ox = mcx - meshSpan * 0.5f
        val oy = mcy - meshSpan * 0.5f
        face.pts106?.forEach { pt ->
            val px = (pt[0] - ox) * scale
            val py = (pt[1] - oy) * scale
            if (px in 0.0..359.0 && py in 0.0..359.0) {
                Imgproc.circle(meshUp, Point(px, py), 2, Scalar(160.0, 230.0, 0.0), -1)
            }
        }
        face.kps5.forEach { pt ->
            val px = (pt[0] - ox) * scale
            val py = (pt[1] - oy) * scale
            if (px in 0.0..359.0 && py in 0.0..359.0) {
                Imgproc.circle(meshUp, Point(px, py), 4, Scalar(248.0, 189.0, 56.0), -1)
            }
        }
        map["landmark_mesh"] = enhancer.matToBitmap(meshUp)
        meshUp.release()
        return map
    }

    private fun computeCheekLabMean(aligned112Bgr: Mat): Pair<Float, Float> {
        val lab = Mat()
        Imgproc.cvtColor(aligned112Bgr, lab, Imgproc.COLOR_BGR2Lab)
        val bytes = ByteArray(112 * 112 * 3)
        lab.get(0, 0, bytes)
        lab.release()
        var sumA = 0.0
        var sumB = 0.0
        var cnt = 0
        for (y in 52 until 80) {
            for (x in 22 until 90) {
                val idx = (y * 112 + x) * 3
                sumA += (bytes[idx + 1].toInt() and 0xFF)
                sumB += (bytes[idx + 2].toInt() and 0xFF)
                cnt++
            }
        }
        return if (cnt > 0) ((sumA / cnt).toFloat() to (sumB / cnt).toFloat()) else (128f to 128f)
    }

    private fun analyzeOcclusionAndPose(srcImg: Mat, face: FaceDetection, metrics: Map<String, Float>): List<String> {
        val flags = mutableListOf<String>()
        val aligned = normCrop112(srcImg, face.kps5)
        val gray = Mat()
        Imgproc.cvtColor(aligned, gray, Imgproc.COLOR_BGR2GRAY)
        val gBytes = ByteArray(112 * 112)
        gray.get(0, 0, gBytes)
        gray.release()
        aligned.release()

        fun bandStd(y0: Int, y1: Int, x0: Int, x1: Int): Float {
            var sum = 0.0
            var sq = 0.0
            var cnt = 0
            for (y in y0 until y1) {
                for (x in x0 until x1) {
                    val v = (gBytes[y * 112 + x].toInt() and 0xFF).toDouble()
                    sum += v
                    sq += v * v
                    cnt++
                }
            }
            val mean = sum / max(1, cnt)
            val variance = max(0.0, sq / max(1, cnt) - mean * mean)
            return sqrt(variance).toFloat()
        }

        if (bandStd(18, 52, 16, 96) < 14f) flags.add("UPPER_FACE_SHADOW_OR_GLARE")
        if (bandStd(48, 78, 22, 90) < 13f) flags.add("MID_FACE_OCCLUDED")
        if (bandStd(74, 106, 24, 88) < 13.5f) flags.add("LOWER_FACE_MASK_OR_OCCLUDED")
        if ((metrics["yaw_symmetry_index"] ?: 1f) < 0.70f) flags.add("SIDE_YAW_ANGLE")
        if (flags.isEmpty()) flags.add("UNOBSTRUCTED_FRONTAL")
        return flags
    }

    private fun dist(a: FloatArray, b: FloatArray): Float =
        hypot((a[0] - b[0]).toDouble(), (a[1] - b[1]).toDouble()).toFloat()

    private fun computeFiswg29Metrics(face: FaceDetection, cheekAb: Pair<Float, Float>): Map<String, Float> {
        val k = face.kps5
        val eyeL = k[0]
        val eyeR = k[1]
        val nose = k[2]
        val mL = k[3]
        val mR = k[4]
        val eyeMid = floatArrayOf((eyeL[0] + eyeR[0]) * 0.5f, (eyeL[1] + eyeR[1]) * 0.5f)
        val mouthMid = floatArrayOf((mL[0] + mR[0]) * 0.5f, (mL[1] + mR[1]) * 0.5f)
        val eyeDist = dist(eyeL, eyeR) + 1e-4f
        val mouthW = dist(mL, mR) + 1e-4f
        val noseEyeDist = dist(nose, eyeMid)
        val noseMouthDist = dist(nose, mouthMid)
        val bw = max(1f, face.bbox[2] - face.bbox[0])
        val bh = max(1f, face.bbox[3] - face.bbox[1])

        val noseToL = abs(nose[0] - eyeL[0])
        val noseToR = abs(eyeR[0] - nose[0])
        val yawSym = (1f - abs(noseToL - noseToR) / eyeDist).coerceIn(0f, 1f)
        val pitchRatio = (noseEyeDist / (noseMouthDist + 1e-4f)).coerceIn(0.2f, 3.0f)
        val rollDeg = Math.toDegrees(atan2((eyeR[1] - eyeL[1]).toDouble(), (eyeR[0] - eyeL[0]).toDouble())).toFloat()

        // Use 106-pt landmarks when available for higher anatomical precision
        val p106 = face.pts106
        val cheekSpan = if (p106 != null && p106.size >= 106) max(eyeDist, dist(p106[1], p106[17])) else bw
        val jawSpan = if (p106 != null && p106.size >= 106) max(eyeDist * 0.8f, dist(p106[5], p106[29])) else bw * 0.82f
        val chinPt = if (p106 != null && p106.size >= 106) p106[0] else floatArrayOf(mouthMid[0], face.bbox[3])
        val browMidY = if (p106 != null && p106.size >= 106) (p106[43][1] + p106[97][1]) * 0.5f else (eyeMid[1] - bh * 0.14f)
        val browToEyeGap = abs(eyeMid[1] - browMidY) / eyeDist
        val nostrilW = if (p106 != null && p106.size >= 106) max(eyeDist * 0.25f, dist(p106[82], p106[85])) else eyeDist * 0.55f
        val lipThick = if (p106 != null && p106.size >= 106) max(2f, dist(p106[62], p106[53])) else mouthW * 0.28f
        val palpW = if (p106 != null && p106.size >= 106) (dist(p106[35], p106[39]) + dist(p106[89], p106[93])) * 0.5f / eyeDist else 0.42f
        val innerCanthus = if (p106 != null && p106.size >= 106) dist(p106[39], p106[89]) / eyeDist else 0.52f
        val canthalTiltDeg = if (p106 != null && p106.size >= 106) {
            Math.toDegrees(atan2((p106[35][1] - p106[39][1]).toDouble(), max(1f, abs(p106[35][0] - p106[39][0])).toDouble())).toFloat()
        } else 0f
        val glabellaGap = if (p106 != null && p106.size >= 106) dist(p106[46], p106[102]) / eyeDist else 0.34f
        val browSpan = if (p106 != null && p106.size >= 106) (dist(p106[43], p106[46]) + dist(p106[97], p106[102])) * 0.5f / eyeDist else 0.65f
        val eyeAper = if (p106 != null && p106.size >= 106) (dist(p106[37], p106[41]) + dist(p106[91], p106[95])) * 0.5f / eyeDist else 0.16f
        val jawL = if (p106 != null && p106.size >= 106) p106[5] else floatArrayOf(face.bbox[0], mouthMid[1])
        val jawR = if (p106 != null && p106.size >= 106) p106[29] else floatArrayOf(face.bbox[2], mouthMid[1])
        val v1x = jawL[0] - chinPt[0]
        val v1y = jawL[1] - chinPt[1]
        val v2x = jawR[0] - chinPt[0]
        val v2y = jawR[1] - chinPt[1]
        val denom = (hypot(v1x.toDouble(), v1y.toDouble()) * hypot(v2x.toDouble(), v2y.toDouble())).toFloat() + 1e-5f
        val jawChinAngle = Math.toDegrees(acos(((v1x * v2x + v1y * v2y) / denom).coerceIn(-1f, 1f).toDouble())).toFloat()

        val noseToChin = max(1f, dist(nose, chinPt))
        val chinHeight = max(1f, abs(chinPt[1] - mouthMid[1]))
        val browToChin = max(1f, abs(chinPt[1] - browMidY))

        return mapOf(
            "brow_to_eye_gap_ratio" to browToEyeGap,
            "eye_to_nose_bridge_ratio" to (noseEyeDist / eyeDist),
            "nostril_to_eye_span_ratio" to (nostrilW / eyeDist),
            "ear_to_ear_span_ratio" to (bw / eyeDist),
            "cheekbone_width_ratio" to (cheekSpan / eyeDist),
            "lip_thickness_to_width" to (lipThick / mouthW),
            "upper_to_lower_lip_balance" to 1.0f,
            "mouth_width_to_eye_span" to (mouthW / eyeDist),
            "philtrum_length_ratio" to (noseMouthDist / eyeDist),
            "bigonial_jaw_width_ratio" to (jawSpan / eyeDist),
            "chin_to_jaw_height_ratio" to (chinHeight / jawSpan),
            "yaw_symmetry_index" to yawSym,
            "pitch_ratio" to pitchRatio,
            "roll_angle_deg" to rollDeg,
            "facial_height_to_width_index" to (browToChin / (cheekSpan + 1e-4f)),
            "palpebral_eye_width_ratio" to palpW,
            "inner_canthus_span_ratio" to innerCanthus,
            "mid_to_lower_face_ratio" to (noseEyeDist / noseToChin),
            "lower_third_chin_ratio" to ((noseMouthDist + lipThick) / (chinHeight + 1e-4f)),
            "cupids_bow_notch_ratio" to (lipThick / eyeDist),
            "canthal_tilt_deg" to canthalTiltDeg,
            "glabella_brow_gap_ratio" to glabellaGap,
            "brow_span_ratio" to browSpan,
            "nasal_bridge_len_ratio" to (noseEyeDist / eyeDist),
            "alar_to_mouth_ratio" to (nostrilW / mouthW),
            "mandibular_taper_ratio" to (jawSpan / (cheekSpan + 1e-4f)),
            "eye_aperture_ratio" to eyeAper,
            "jaw_chin_angle_deg" to jawChinAngle,
            "cheek_a_mean" to cheekAb.first,
            "cheek_b_mean" to cheekAb.second
        )
    }

    private fun evaluatePair29(a: FaceProfileData, b: FaceProfileData, relearn: RelearnState): PairComparisonResult {
        val mA = a.fiswgMetrics
        val mB = b.fiswgMetrics
        val lA = a.zoneLbps
        val lB = b.zoneLbps

        fun tex(key: String): Float {
            val va = lA[key] ?: return 0.78f
            val vb = lB[key] ?: return 0.78f
            return cosine(va, vb).coerceIn(0f, 1f)
        }

        val eyeTex = tex("eyes")
        val noseTex = tex("nose")
        val lipTex = tex("lips")
        val foreheadTex = tex("forehead")
        val philTex = tex("philtrum")
        val cheekL = tex("left_cheek")
        val cheekR = tex("right_cheek")
        val cheekTex = max(cheekL, cheekR)
        val earTex = max(tex("left_ear"), tex("right_ear"))
        val alignedEdge = tex("aligned_edge")

        val adaCos = cosine(a.adaEmbedding, b.adaEmbedding)
        val arcCos = cosine(a.arcEmbedding, b.arcEmbedding)
        val ageGap = abs(a.detection.estimatedAge - b.detection.estimatedAge)
        val minAge = min(a.detection.estimatedAge, b.detection.estimatedAge)
        val genderConsistent = (a.detection.estimatedGender == b.detection.estimatedGender) ||
            a.detection.estimatedGender == "Unknown" || b.detection.estimatedGender == "Unknown"

        val zones = mutableListOf<ZoneComparison>()
        fun addZone(name: String, plain: String, zKey: String, isOk: Boolean, scorePct: Float, hint: String, obs: String, detail: String) {
            zones.add(
                ZoneComparison(
                    zoneKey = zKey,
                    zoneName = name,
                    plainName = plain,
                    status = if (isOk) "MATCH" else "VARIANCE",
                    agreementPct = ((scorePct.coerceIn(0f, 100f) * 10f).roundToInt() / 10f),
                    observation = obs,
                    inspectHint = hint,
                    detail = detail
                )
            )
        }

        // 1
        addZone("1. Eyes & Eyelid Crease", "Eyes & Eyelids", "eyes", eyeTex >= 0.76f, eyeTex * 100f,
            "Compare inner eye corners, eyelid fold, and spacing.", if (eyeTex >= 0.76f) "Eye shape & crease match." else "Eye area varies (check glare/squinting).",
            "Periocular LBP+edge ${(eyeTex * 100).roundToInt()}%")
        // 2
        val browDiff = abs((mA["brow_to_eye_gap_ratio"] ?: 0f) - (mB["brow_to_eye_gap_ratio"] ?: 0f))
        addZone("2. Eyebrow Arch & Ridge", "Eyebrows", "eyes", browDiff <= 0.10f, (1f - browDiff * 3.5f) * 100f,
            "Check eyebrow arch and height above eyes.", if (browDiff <= 0.10f) "Eyebrow height matches." else "Eyebrow height shifts slightly.",
            "Δ brow-gap ${round3(browDiff)}")
        // 3
        val bridgeDiff = abs((mA["eye_to_nose_bridge_ratio"] ?: 0f) - (mB["eye_to_nose_bridge_ratio"] ?: 0f))
        val nostrilDiff = abs((mA["nostril_to_eye_span_ratio"] ?: 0f) - (mB["nostril_to_eye_span_ratio"] ?: 0f))
        addZone("3. Nose Bridge & Nostrils", "Nose Shape & Width", "nose", bridgeDiff <= 0.13f && nostrilDiff <= 0.13f,
            ((max(0f, 1f - bridgeDiff * 2.8f) + max(0f, 1f - nostrilDiff * 2.8f)) * 50f),
            "Compare nose length, tip shape, and nostril width.", if (bridgeDiff <= 0.13f && nostrilDiff <= 0.13f) "Nose proportions match." else "Nose proportions vary slightly.",
            "Δ bridge ${round3(bridgeDiff)} • Δ nostril ${round3(nostrilDiff)}")
        // 4
        val earDiff = abs((mA["ear_to_ear_span_ratio"] ?: 0f) - (mB["ear_to_ear_span_ratio"] ?: 0f))
        addZone("4. Ears & Temple Span (L & R)", "Ears & Side Profile", "ears_pair", earDiff <= 0.25f, (1f - earDiff * 1.4f) * 100f,
            "Compare outer ear rim, inner folds, and lobe shape.", if (earDiff <= 0.25f) "Ear contour matches." else "Ear span differs (hair/yaw angle).",
            "Δ ear-span ${round3(earDiff)} • tex ${(earTex * 100).roundToInt()}%")
        // 5
        val cheekDiff = abs((mA["cheekbone_width_ratio"] ?: 0f) - (mB["cheekbone_width_ratio"] ?: 0f))
        addZone("5. Cheekbones & Malar Contour", "Cheekbone Width", "left_cheek", cheekDiff <= 0.19f, (1f - cheekDiff * 2.0f) * 100f,
            "Check cheekbone fullness and outer curve.", if (cheekDiff <= 0.19f) "Cheekbone contour matches." else "Cheek width varies slightly.",
            "Δ cheek ${round3(cheekDiff)}")
        // 6
        addZone("6. Cheek Skin & Nasolabial Folds", "Skin Texture & Marks", "right_cheek", cheekTex >= 0.75f, cheekTex * 100f,
            "Look for matching moles, pores, or smile lines.", if (cheekTex >= 0.75f) "Cheek skin texture consistent." else "Skin texture varies (blur/lighting).",
            "Malar LBP+edge ${(cheekTex * 100).roundToInt()}%")
        // 7
        val lipThickDiff = abs((mA["lip_thickness_to_width"] ?: 0f) - (mB["lip_thickness_to_width"] ?: 0f))
        addZone("7. Lip Thickness & Cupid's Bow", "Lips & Lip Line", "lips", lipThickDiff <= 0.11f, (1f - lipThickDiff * 3.2f) * 100f,
            "Compare upper lip curve and fullness.", if (lipThickDiff <= 0.11f) "Lip fullness matches." else "Lip fullness shifts slightly.",
            "Δ lip-thick ${round3(lipThickDiff)}")
        // 8
        val mouthDiff = abs((mA["mouth_width_to_eye_span"] ?: 0f) - (mB["mouth_width_to_eye_span"] ?: 0f))
        val philDiff = abs((mA["philtrum_length_ratio"] ?: 0f) - (mB["philtrum_length_ratio"] ?: 0f))
        addZone("8. Mouth Width & Philtrum Length", "Mouth Width", "lips", mouthDiff <= 0.16f && philDiff <= 0.13f, (1f - mouthDiff * 2.4f) * 100f,
            "Check mouth corners beneath eyes and upper lip gap.", if (mouthDiff <= 0.16f && philDiff <= 0.13f) "Mouth width & philtrum match." else "Mouth width shifts (expression).",
            "Δ mouth ${round3(mouthDiff)} • Δ philtrum ${round3(philDiff)}")
        // 9
        val jawDiff = abs((mA["bigonial_jaw_width_ratio"] ?: 0f) - (mB["bigonial_jaw_width_ratio"] ?: 0f))
        val chinDiff = abs((mA["chin_to_jaw_height_ratio"] ?: 0f) - (mB["chin_to_jaw_height_ratio"] ?: 0f))
        addZone("9. Jawline & Chin Geometry", "Jawline & Chin", "jaw_chin", jawDiff <= 0.22f && chinDiff <= 0.16f, (1f - (jawDiff + chinDiff) * 1.4f) * 100f,
            "Compare lower jaw angle and chin depth.", if (jawDiff <= 0.22f && chinDiff <= 0.16f) "Jawline & chin match." else "Jaw/chin varies slightly.",
            "Δ jaw ${round3(jawDiff)} • Δ chin ${round3(chinDiff)}")
        // 10
        val minYaw = min(mA["yaw_symmetry_index"] ?: 1f, mB["yaw_symmetry_index"] ?: 1f)
        val pitchDiff = abs((mA["pitch_ratio"] ?: 1f) - (mB["pitch_ratio"] ?: 1f))
        val rollDiff = abs((mA["roll_angle_deg"] ?: 0f) - (mB["roll_angle_deg"] ?: 0f))
        val poseScore = ((minYaw * 0.50f) + (max(0f, 1f - pitchDiff * 1.2f) * 0.25f) + (max(0f, 1f - rollDiff / 45f) * 0.25f)) * 100f
        addZone("10. Head Angle & 3-Axis Pose", "Head Angle (Yaw/Pitch/Roll)", "landmark_mesh", minYaw >= 0.65f && pitchDiff <= 0.45f && rollDiff <= 20f, poseScore,
            "Check head turn (yaw), tilt (pitch/roll).", if (minYaw >= 0.65f && pitchDiff <= 0.45f) "Compatible frontal pose." else "Head angle differs between photos.",
            "Yaw ${round2(minYaw)} • Δ pitch ${round2(pitchDiff)} • Δ roll ${round2(rollDiff)}°")
        // 11
        addZone("11. Forehead & Hairline Contour", "Forehead & Hairline", "forehead", foreheadTex >= 0.76f, foreheadTex * 100f,
            "Compare forehead height & hairline.", if (foreheadTex >= 0.76f) "Forehead & hairline align." else "Forehead/hairline differs slightly.",
            "Forehead LBP ${(foreheadTex * 100).roundToInt()}%")
        // 12
        val fIdxDiff = abs((mA["facial_height_to_width_index"] ?: 0f) - (mB["facial_height_to_width_index"] ?: 0f))
        addZone("12. Overall Facial Height-to-Width", "Overall Face Shape", "enhanced_full", fIdxDiff <= 0.17f, (1f - fIdxDiff * 2.4f) * 100f,
            "Compare overall face length-to-width ratio.", if (fIdxDiff <= 0.17f) "Overall face shape matches." else "Lens distance stretches ratio slightly.",
            "Δ facial-idx ${round3(fIdxDiff)}")
        // 13
        val palpDiff = abs((mA["palpebral_eye_width_ratio"] ?: 0f) - (mB["palpebral_eye_width_ratio"] ?: 0f))
        val canthDiff = abs((mA["inner_canthus_span_ratio"] ?: 0f) - (mB["inner_canthus_span_ratio"] ?: 0f))
        addZone("13. Eye Corner & Palpebral Span", "Eye Width & Spacing", "eyes", palpDiff <= 0.09f && canthDiff <= 0.11f, (1f - (palpDiff + canthDiff) * 2.4f) * 100f,
            "Compare inner-to-outer eye corner width.", if (palpDiff <= 0.09f && canthDiff <= 0.11f) "Eye corner spacing matches." else "Eye spacing shifts slightly.",
            "Δ palp ${round3(palpDiff)} • Δ canthus ${round3(canthDiff)}")
        // 14
        val thirdsDiff = abs((mA["mid_to_lower_face_ratio"] ?: 0f) - (mB["mid_to_lower_face_ratio"] ?: 0f))
        addZone("14. Mid-Face to Lower-Face Thirds", "Facial Thirds Balance", "landmark_mesh", thirdsDiff <= 0.15f, (1f - thirdsDiff * 2.4f) * 100f,
            "Compare eyes-to-nose vs nose-to-chin.", if (thirdsDiff <= 0.15f) "Facial thirds match." else "Vertical thirds shift with pitch.",
            "Δ thirds ${round3(thirdsDiff)}")
        // 15
        val lowerDiff = abs((mA["lower_third_chin_ratio"] ?: 0f) - (mB["lower_third_chin_ratio"] ?: 0f))
        addZone("15. Nose-to-Lip & Chin Harmony", "Lower Face Alignment", "lips", lowerDiff <= 0.45f, (1f - lowerDiff * 1.1f) * 100f,
            "Compare philtrum height relative to chin depth.", if (lowerDiff <= 0.45f) "Lower-face balance matches." else "Lower-face shifts (smile/jaw).",
            "Δ lower-3rd ${round3(lowerDiff)}")
        // 16
        addZone("16. Ear & Temple Micro-Texture", "Ear Ridge Detail", "ears_pair", earTex >= 0.65f, earTex * 100f,
            "Inspect fine ear ridges and temple hairline.", if (earTex >= 0.65f) "Ear ridge texture consistent." else "Ear detail differs (hair/angle).",
            "Ear LBP+edge ${(earTex * 100).roundToInt()}%")
        // 17
        val notchDiff = abs((mA["cupids_bow_notch_ratio"] ?: 0f) - (mB["cupids_bow_notch_ratio"] ?: 0f))
        addZone("17. Philtral Dimple & Cupid's Bow Notch", "Philtral Groove & Lip Notch", "lips", philTex >= 0.70f && notchDiff <= 0.045f,
            ((philTex * 0.65f) + (max(0f, 1f - notchDiff * 10f) * 0.35f)) * 100f,
            "Compare central philtral groove depth.", if (philTex >= 0.70f) "Philtral groove & notch match." else "Philtral shading differs slightly.",
            "Philtrum tex ${(philTex * 100).roundToInt()}% • Δ notch ${round3(notchDiff)}")
        // 18
        val tiltDiff = abs((mA["canthal_tilt_deg"] ?: 0f) - (mB["canthal_tilt_deg"] ?: 0f))
        addZone("18. Canthal Tilt & Palpebral Axis", "Eye Slant / Canthal Tilt", "eyes", tiltDiff <= 5.0f, (1f - tiltDiff / 12f) * 100f,
            "Compare upward/downward eye corner slant.", if (tiltDiff <= 5.0f) "Canthal tilt matches." else "Canthal tilt shifts with angle.",
            "Δ tilt ${round2(tiltDiff)}°")
        // 19
        val glabDiff = abs((mA["glabella_brow_gap_ratio"] ?: 0f) - (mB["glabella_brow_gap_ratio"] ?: 0f))
        val bspanDiff = abs((mA["brow_span_ratio"] ?: 0f) - (mB["brow_span_ratio"] ?: 0f))
        addZone("19. Glabella Span & Brow Length", "Inner Brow Spacing", "eyes", glabDiff <= 0.11f && bspanDiff <= 0.13f,
            ((max(0f, 1f - glabDiff * 3.5f) + max(0f, 1f - bspanDiff * 3.0f)) * 50f),
            "Compare gap between inner eyebrows.", if (glabDiff <= 0.11f) "Inner brow spacing matches." else "Brow spacing varies slightly.",
            "Δ glabella ${round3(glabDiff)} • Δ span ${round3(bspanDiff)}")
        // 20
        val nbDiff = abs((mA["nasal_bridge_len_ratio"] ?: 0f) - (mB["nasal_bridge_len_ratio"] ?: 0f))
        val amDiff = abs((mA["alar_to_mouth_ratio"] ?: 0f) - (mB["alar_to_mouth_ratio"] ?: 0f))
        addZone("20. Nasal Radix-to-Tip & Alar Ratio", "Nasal Bridge & Alar Proportion", "nose", nbDiff <= 0.13f && amDiff <= 0.15f,
            ((max(0f, 1f - nbDiff * 3.0f) + max(0f, 1f - amDiff * 2.5f)) * 50f),
            "Compare nasal root-to-tip & nostril/mouth ratio.", if (nbDiff <= 0.13f) "Nasal bridge ratio matches." else "Nasal bridge varies with pitch.",
            "Δ radix ${round3(nbDiff)} • Δ alar ${round3(amDiff)}")
        // 21
        addZone("21. Oral Commissure & Vermilion Texture", "Lip Texture & Corners", "lips", lipTex >= 0.74f, lipTex * 100f,
            "Inspect lip surface texture & mouth corners.", if (lipTex >= 0.74f) "Lip texture matches." else "Lip texture varies (lighting/color).",
            "Perioral LBP+edge ${(lipTex * 100).roundToInt()}%")
        // 22
        val taperDiff = abs((mA["mandibular_taper_ratio"] ?: 0f) - (mB["mandibular_taper_ratio"] ?: 0f))
        addZone("22. Mandibular Taper (Gonion/Zygion)", "Jaw-to-Cheek Taper", "jaw_chin", taperDiff <= 0.09f, (1f - taperDiff * 4.0f) * 100f,
            "Compare cheekbone-to-jawline taper.", if (taperDiff <= 0.09f) "Jawline taper matches." else "Jawline taper varies slightly.",
            "Δ taper ${round3(taperDiff)}")
        // 23
        val bilatCheek = min(cheekL, cheekR)
        addZone("23. Bilateral Malar Consistency", "Both Cheeks Consistency", "left_cheek", bilatCheek >= 0.70f, bilatCheek * 100f,
            "Verify both left and right cheeks agree.", if (bilatCheek >= 0.70f) "Both cheeks consistent." else "One cheek differs in light/hair.",
            "Min malar LBP+edge ${(bilatCheek * 100).roundToInt()}%")
        // 24
        addZone("24. Nasal Dorsum & Glabella Texture", "Nose Bridge Texture", "nose", noseTex >= 0.74f, noseTex * 100f,
            "Inspect nasal bridge shading & pores.", if (noseTex >= 0.74f) "Nasal bridge shading matches." else "Nasal bridge varies (glare/glasses).",
            "Dorsum LBP+edge ${(noseTex * 100).roundToInt()}%")
        // 25
        val aperDiff = abs((mA["eye_aperture_ratio"] ?: 0f) - (mB["eye_aperture_ratio"] ?: 0f))
        addZone("25. Palpebral Aperture Height", "Eyelid Opening Height", "eyes", aperDiff <= 0.06f, (1f - aperDiff * 7.5f) * 100f,
            "Compare vertical eyelid opening height.", if (aperDiff <= 0.06f) "Eyelid openness matches." else "Eyelid openness shifts (blink/squint).",
            "Δ aperture ${round3(aperDiff)}")
        // 26
        val jAngleDiff = abs((mA["jaw_chin_angle_deg"] ?: 0f) - (mB["jaw_chin_angle_deg"] ?: 0f))
        addZone("26. Mandibular Chin Angle", "Chin Point & Jaw Angle", "jaw_chin", jAngleDiff <= 10f, (1f - jAngleDiff / 25f) * 100f,
            "Compare pointed vs square chin angle.", if (jAngleDiff <= 10f) "Chin angle matches." else "Chin angle shifts (tilt/shadow).",
            "Δ jaw-angle ${round2(jAngleDiff)}°")
        // 27
        val da = (mA["cheek_a_mean"] ?: 128f) - (mB["cheek_a_mean"] ?: 128f)
        val db = (mA["cheek_b_mean"] ?: 128f) - (mB["cheek_b_mean"] ?: 128f)
        val deltaAb = sqrt((da * da + db * db).toDouble()).toFloat()
        addZone("27. Normalized Skin Chrominance (LAB)", "Skin Tone Consistency", "right_cheek", deltaAb <= 15f, (1f - deltaAb / 35f) * 100f,
            "Compare white-balance-normalized skin tone.", if (deltaAb <= 15f) "Skin tone consistent." else "Warm/cool color cast shift.",
            "CIE LAB Δ(a*,b*) = ${round2(deltaAb)}")
        // 28
        addZone("28. Aligned Full-Face Contour (Sobel)", "Full-Face Edge Structure", "enhanced_full", alignedEdge >= 0.70f, alignedEdge * 100f,
            "Compare pose-normalized full-face edges.", if (alignedEdge >= 0.70f) "Aligned face edges match." else "Edge contours vary (blur/glasses).",
            "112×112 Sobel sim ${(alignedEdge * 100).roundToInt()}%")
        // 29: Age-Progression & Bone-Anchored Invariance
        val boneIndices = listOf(2, 3, 4, 12, 17, 18, 19, 21)
        val boneScores = boneIndices.mapNotNull { zones.getOrNull(it)?.agreementPct }
        val boneMeanPct = if (boneScores.isNotEmpty()) ((boneScores.average().toFloat() * 10f).roundToInt() / 10f) else 0f
        val ageInvOk = boneMeanPct >= 72f && genderConsistent
        val ageRegime = when {
            ageGap >= 6 && minAge < 18 -> "CHILD_TO_ADULT_GROWTH"
            ageGap >= 10 -> "ADULT_AGING_PROGRESSION"
            else -> "SAME_ERA_COMPARISON"
        }
        val ageObs = if (ageRegime == "SAME_ERA_COMPARISON") {
            "Similar age era (~${a.detection.estimatedAge} vs ~${b.detection.estimatedAge}y); bone-anchored match $boneMeanPct%."
        } else if (ageInvOk) {
            "Detected ~${ageGap}y gap (${a.detection.estimatedAge} vs ${b.detection.estimatedAge}y); bone-anchored match $boneMeanPct% explains soft-tissue aging."
        } else {
            "Gap ~${ageGap}y (${a.detection.estimatedAge} vs ${b.detection.estimatedAge}y); bone-anchored ratios agree $boneMeanPct%."
        }
        addZone("29. Age-Progression & Bone Invariance", "Age Growth & Bone Match", "landmark_mesh", ageInvOk,
            if (genderConsistent) boneMeanPct else min(boneMeanPct, 45f),
            "Orbital spacing, nasal root & ear contours remain stable across aging.", ageObs,
            "Regime: $ageRegime • Bone $boneMeanPct%")

        // Always sort VARIANCE rows first (lowest agreement % at the top)
        val sortedZones = zones.sortedWith(
            compareBy<ZoneComparison> { if (it.status != "MATCH") 0 else 1 }
                .thenBy { if (it.status != "MATCH") it.agreementPct else -it.agreementPct }
        )

        val matchedCount = sortedZones.count { it.status == "MATCH" }
        val totalZones = max(1, sortedZones.size)
        val fiswgRatio = (matchedCount.toFloat() / totalZones + relearn.zoneBiasOffset).coerceIn(0f, 1f)
        val deepSim = (max(adaCos, arcCos) * 0.65f + min(adaCos, arcCos) * 0.35f + relearn.adaBiasOffset).coerceIn(0f, 1f)

        val discrepancyCount = totalZones - matchedCount
        var penalty = 0f
        if (discrepancyCount >= 10 && deepSim < 0.50f && !(ageGap >= 8 && ageInvOk)) {
            penalty = min(0.16f, (discrepancyCount - 9) * 0.018f)
        }

        val fused = (0.70f * deepSim + 0.30f * fiswgRatio - penalty).coerceIn(0f, 1f)
        val pct = (((fused - 0.15f) / (0.75f - 0.15f)) * 100f).coerceIn(0f, 100f)

        val label = when {
            fused >= 0.44f && deepSim >= 0.34f -> "STRONG_MATCH"
            fused >= 0.28f || (deepSim >= 0.20f && fiswgRatio >= 0.65f) || (ageGap >= 8 && ageInvOk && deepSim >= 0.14f) -> "BORDERLINE_REVIEW"
            else -> "IDENTITY_MISMATCH"
        }

        val pointers = sortedZones.filter { it.status != "MATCH" }.take(6).map {
            DiscrepancyPointer(it.zoneKey, it.plainName, it.agreementPct, it.inspectHint)
        }
        val strong = sortedZones.filter { it.status == "MATCH" }.take(5).map {
            "${it.plainName} (${it.agreementPct}%)"
        }
        val gist = "${a.faceId} ↔ ${b.faceId}: AdaFace=${round2(adaCos)}, ArcFace=${round2(arcCos)}, Zones=$matchedCount/$totalZones, Bone=${boneMeanPct}%, AgeGap=${ageGap}y."

        return PairComparisonResult(
            faceAId = a.faceId,
            faceBId = b.faceId,
            decisionLabel = label,
            fusedScore = (fused * 10000).roundToInt() / 10000f,
            matchPct = (pct * 100).roundToInt() / 100f,
            adaCosine = (adaCos * 10000).roundToInt() / 10000f,
            arcCosine = (arcCos * 10000).roundToInt() / 10000f,
            matchedZones = matchedCount,
            totalZones = totalZones,
            ageGapYears = ageGap,
            ageInvariantMatch = ageInvOk,
            boneScorePct = boneMeanPct,
            zonesVarianceFirst = sortedZones,
            discrepancyPointers = pointers,
            strongestMatches = strong,
            simpleGist = gist
        )
    }

    private fun buildAuditJsonString(
        decision: String,
        unifiedScore: Float,
        matchPct: Float,
        appliedRot: Int,
        elapsedMs: Long,
        orderModeLabel: String,
        profiles: List<FaceProfileData>,
        pairs: List<PairComparisonResult>,
        relearn: RelearnState
    ): String {
        val root = JSONObject().apply {
            put("app", "VeriSight KYC v1.0.0")
            put("decision", decision)
            put("unified_score", unifiedScore.toDouble())
            put("match_pct", matchPct.toDouble())
            put("applied_rotation_deg", appliedRot)
            put("processing_time_ms", elapsedMs)
            put("order_mode", orderModeLabel)
            put("relearn_calibration", JSONObject().apply {
                put("same", relearn.confirmedSameCount)
                put("diff", relearn.confirmedDiffCount)
                put("ada_bias", relearn.adaBiasOffset.toDouble())
            })
            put("faces", JSONArray().apply {
                profiles.forEach { p ->
                    put(JSONObject().apply {
                        put("face_id", p.faceId)
                        put("role", p.role)
                        put("age", p.detection.estimatedAge)
                        put("gender", p.detection.estimatedGender)
                        put("live_prob", p.liveProbability.toDouble())
                        put("occlusion", JSONArray(p.occlusionFlags))
                        put("steps", JSONArray(p.enhancementSteps))
                    })
                }
            })
            put("pairs", JSONArray().apply {
                pairs.forEach { pr ->
                    put(JSONObject().apply {
                        put("pair", "${pr.faceAId} <-> ${pr.faceBId}")
                        put("verdict", pr.decisionLabel)
                        put("fused", pr.fusedScore.toDouble())
                        put("match_pct", pr.matchPct.toDouble())
                        put("adaface", pr.adaCosine.toDouble())
                        put("arcface", pr.arcCosine.toDouble())
                        put("zones", "${pr.matchedZones}/${pr.totalZones}")
                        put("bone_score_pct", pr.boneScorePct.toDouble())
                        put("age_gap_years", pr.ageGapYears)
                    })
                }
            })
        }
        return root.toString(2)
    }

    private fun computeLbpAndEdgeFromBitmap(bmp: Bitmap): FloatArray {
        val w = 32
        val h = 32
        val scaled = Bitmap.createScaledBitmap(bmp, w, h, true)
        val pixels = IntArray(w * h)
        scaled.getPixels(pixels, 0, w, 0, 0, w, h)
        if (scaled !== bmp) scaled.recycle()
        val gray = IntArray(w * h) { i ->
            val c = pixels[i]
            (((c shr 16) and 0xFF) * 30 + ((c shr 8) and 0xFF) * 59 + (c and 0xFF) * 11) / 100
        }
        return computeLbpAndEdgeFromGray32(gray, 32, 32)
    }

    private fun computeLbpAndEdgeFromMat(bgrMat: Mat, includeSobel: Boolean): FloatArray {
        val g = Mat()
        Imgproc.cvtColor(bgrMat, g, Imgproc.COLOR_BGR2GRAY)
        val g32 = Mat()
        Imgproc.resize(g, g32, Size(32.0, 32.0), 0.0, 0.0, Imgproc.INTER_AREA)
        g.release()
        val bytes = ByteArray(32 * 32)
        g32.get(0, 0, bytes)
        g32.release()
        val gray = IntArray(bytes.size) { i -> bytes[i].toInt() and 0xFF }
        return computeLbpAndEdgeFromGray32(gray, 32, 32)
    }

    private fun computeLbpAndEdgeFromGray32(gray: IntArray, w: Int, h: Int): FloatArray {
        val hist = FloatArray(16)
        val edge = FloatArray(16)
        for (y in 1 until h - 1) {
            for (x in 1 until w - 1) {
                val c = gray[y * w + x]
                var code = 0
                if (gray[(y - 1) * w + x] >= c) code = code or 1
                if (gray[y * w + (x + 1)] >= c) code = code or 2
                if (gray[(y + 1) * w + x] >= c) code = code or 4
                if (gray[y * w + (x - 1)] >= c) code = code or 8
                hist[code] += 1f

                val gx = gray[y * w + (x + 1)] - gray[y * w + (x - 1)]
                val gy = gray[(y + 1) * w + x] - gray[(y - 1) * w + x]
                val mag = sqrt((gx * gx + gy * gy).toDouble()).toFloat()
                val bin = ((y / 8) * 4 + (x / 8)).coerceIn(0, 15)
                edge[bin] += mag
            }
        }
        val nH = l2Normalize(hist)
        val nE = l2Normalize(edge)
        return l2Normalize(FloatArray(32) { i -> if (i < 16) nH[i] * 0.5f else nE[i - 16] * 0.5f })
    }

    fun renderAnnotatedMap(imgBgr: Mat, faces: List<FaceDetection>): Bitmap {
        val canvas = imgBgr.clone()
        val h = canvas.rows()
        val w = canvas.cols()
        val sc = min(1.0, 960.0 / max(1, max(w, h)).toDouble())
        val draw = if (sc < 1.0) {
            val r = Mat()
            Imgproc.resize(canvas, r, Size(w * sc, h * sc), 0.0, 0.0, Imgproc.INTER_AREA)
            canvas.release()
            r
        } else canvas
        faces.forEachIndexed { idx, f ->
            val color = if (idx == 0) Scalar(160.0, 230.0, 0.0) else Scalar(248.0, 189.0, 56.0)
            val x1 = f.bbox[0] * sc
            val y1 = f.bbox[1] * sc
            val x2 = f.bbox[2] * sc
            val y2 = f.bbox[3] * sc
            Imgproc.rectangle(draw, Point(x1, y1), Point(x2, y2), color, 3)
            Imgproc.putText(draw, "FACE_${idx + 1}", Point(x1, max(20.0, y1 - 8.0)), Imgproc.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)
        }
        val bmp = enhancer.matToBitmap(draw)
        draw.release()
        return bmp
    }

    fun renderDualAnnotatedMap(imgA: Mat, facesA: List<FaceDetection>, imgB: Mat, facesB: List<FaceDetection>): Bitmap {
        val targetH = 420.0
        fun resizeAnnotated(src: Mat, faces: List<FaceDetection>, prefix: String, color: Scalar): Mat {
            val sc = targetH / max(1, src.rows()).toDouble()
            val dst = Mat()
            Imgproc.resize(src, dst, Size(max(1.0, src.cols() * sc), targetH), 0.0, 0.0, Imgproc.INTER_AREA)
            faces.forEachIndexed { i, f ->
                val x1 = f.bbox[0] * sc
                val y1 = f.bbox[1] * sc
                val x2 = f.bbox[2] * sc
                val y2 = f.bbox[3] * sc
                Imgproc.rectangle(dst, Point(x1, y1), Point(x2, y2), color, 2)
                Imgproc.putText(dst, "${prefix}_${i + 1}", Point(x1, max(18.0, y1 - 6.0)), Imgproc.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
            }
            return dst
        }
        val mA = resizeAnnotated(imgA, facesA, "REF", Scalar(160.0, 230.0, 0.0))
        val mB = resizeAnnotated(imgB, facesB, "PROBE", Scalar(248.0, 189.0, 56.0))
        val combined = Mat()
        Core.hconcat(listOf(mA, mB), combined)
        mA.release()
        mB.release()
        val bmp = enhancer.matToBitmap(combined)
        combined.release()
        return bmp
    }

    private fun round2(v: Float): Float = (v * 100f).roundToInt() / 100f
    private fun round3(v: Float): Float = (v * 1000f).roundToInt() / 1000f

    companion object {
        fun l2Normalize(v: FloatArray): FloatArray {
            var sum = 0.0
            for (x in v) sum += x * x
            val norm = sqrt(sum).toFloat() + 1e-8f
            return FloatArray(v.size) { i -> v[i] / norm }
        }

        fun cosine(a: FloatArray, b: FloatArray): Float {
            val n = min(a.size, b.size)
            var dot = 0f
            for (i in 0 until n) dot += a[i] * b[i]
            return dot.coerceIn(-1f, 1f)
        }
    }
}
