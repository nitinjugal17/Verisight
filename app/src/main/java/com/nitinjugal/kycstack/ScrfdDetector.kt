package com.nitinjugal.kycstack

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtSession
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

class ScrfdDetector(private val repo: ModelRepository) {

    data class UprightResult(
        val imageBgr: Mat,
        val faces: List<FaceDetection>,
        val appliedRotationDeg: Int
    )

    fun detectUprightSmart(
        srcBgr: Mat,
        minFaces: Int = 1,
        findAllFaces: Boolean = true,
        useNnapi: Boolean = false
    ): UprightResult {
        val tDet = System.currentTimeMillis()
        val detSession = repo.openSession("det_10g.onnx", useNnapi = useNnapi)
        var bestAngle = 0
        var bestImg = srcBgr.clone()
        var bestFaces = emptyList<FaceDetection>()

        try {
            val angles = intArrayOf(0, 90, 270, 180)
            for (angle in angles) {
                val cand = rotateMat(srcBgr, angle)
                var faces = runDetector(detSession, cand, 640, 0.35f, 12)
                if (faces.size < minFaces) {
                    val lowThresh = runDetector(detSession, cand, 640, 0.22f, 8)
                    if (lowThresh.size > faces.size) faces = lowThresh
                }
                if (faces.size > bestFaces.size) {
                    if (bestImg !== cand) bestImg.release()
                    bestImg = cand
                    bestFaces = faces
                    bestAngle = angle
                    if (faces.size >= minFaces && !findAllFaces) break
                } else {
                    cand.release()
                }
                if (angle == 0 && faces.size >= max(2, minFaces)) {
                    break
                }
            }

            // Zoomed crop re-pass when full-image detection found < 2 faces
            if (findAllFaces && bestFaces.size < 2) {
                val merged = bestFaces.toMutableList()
                val h = bestImg.rows()
                val w = bestImg.cols()
                val regions = listOf(
                    Rect(0, 0, w / 2 + w / 10, h),
                    Rect(max(0, w / 2 - w / 10), 0, w - max(0, w / 2 - w / 10), h),
                    Rect(0, 0, w, h / 2 + h / 10),
                    Rect(0, max(0, h / 2 - h / 10), w, h - max(0, h / 2 - h / 10))
                )
                for (r in regions) {
                    if (r.width < 32 || r.height < 32) continue
                    val crop = Mat(bestImg, r)
                    val tileFaces = runDetector(detSession, crop, 640, 0.24f, 10)
                    crop.release()
                    for (tf in tileFaces) {
                        val mapped = FaceDetection(
                            bbox = floatArrayOf(
                                tf.bbox[0] + r.x,
                                tf.bbox[1] + r.y,
                                tf.bbox[2] + r.x,
                                tf.bbox[3] + r.y
                            ),
                            score = tf.score,
                            kps5 = Array(5) { idx ->
                                floatArrayOf(tf.kps5[idx][0] + r.x, tf.kps5[idx][1] + r.y)
                            }
                        )
                        if (merged.none { iou(it.bbox, mapped.bbox) >= 0.30f }) {
                            merged.add(mapped)
                        }
                    }
                }
                bestFaces = merged
            }
        } finally {
            detSession.close()
            repo.markSessionComplete("det_10g.onnx", System.currentTimeMillis() - tDet)
        }

        // Attach 106 landmarks & age/gender sequentially to keep RAM bounded
        if (bestFaces.isNotEmpty()) {
            enrichLandmarksAndAge(bestImg, bestFaces, useNnapi = useNnapi)
        }
        return UprightResult(bestImg, bestFaces, bestAngle)
    }

    private fun enrichLandmarksAndAge(imgBgr: Mat, faces: List<FaceDetection>, useNnapi: Boolean = false) {
        val tLm = System.currentTimeMillis()
        val lmSession = repo.openSession("2d106det.onnx", useNnapi = useNnapi)
        try {
            val lmInputName = lmSession.inputNames.first()
            for (face in faces) {
                face.pts106 = predict106Landmarks(lmSession, lmInputName, imgBgr, face.bbox)
            }
        } finally {
            lmSession.close()
            repo.markSessionComplete("2d106det.onnx", System.currentTimeMillis() - tLm)
        }

        val tGa = System.currentTimeMillis()
        val gaSession = repo.openSession("genderage.onnx", useNnapi = useNnapi)
        try {
            val gaInputName = gaSession.inputNames.first()
            for (face in faces) {
                val (age, gender) = predictGenderAge(gaSession, gaInputName, imgBgr, face.bbox)
                face.estimatedAge = age
                face.estimatedGender = gender
            }
        } finally {
            gaSession.close()
            repo.markSessionComplete("genderage.onnx", System.currentTimeMillis() - tGa)
        }
    }

    private fun predict106Landmarks(
        session: OrtSession,
        inputName: String,
        imgBgr: Mat,
        bbox: FloatArray
    ): Array<FloatArray>? {
        val bw = max(1f, bbox[2] - bbox[0])
        val bh = max(1f, bbox[3] - bbox[1])
        val cx = (bbox[0] + bbox[2]) * 0.5f
        val cy = (bbox[1] + bbox[3]) * 0.5f
        val scale = 192f / (max(bw, bh) * 1.5f)
        val m = Mat(2, 3, CvType.CV_64F).apply {
            put(0, 0, scale.toDouble(), 0.0, (96.0 - cx * scale))
            put(1, 0, 0.0, scale.toDouble(), (96.0 - cy * scale))
        }
        val crop = Mat()
        Imgproc.warpAffine(imgBgr, crop, m, Size(192.0, 192.0), Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0))
        val rgb = Mat()
        Imgproc.cvtColor(crop, rgb, Imgproc.COLOR_BGR2RGB)
        val blob = matToNchwFloat(rgb, mean = 0f, std = 1f)
        crop.release()
        rgb.release()

        val tensor = OnnxTensor.createTensor(repo.env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 192, 192))
        val out = session.run(mapOf(inputName to tensor))
        val raw = (out[0].value as Array<FloatArray>)[0]
        tensor.close()
        out.close()

        val invM = Mat()
        Imgproc.invertAffineTransform(m, invM)
        val invData = DoubleArray(6)
        invM.get(0, 0, invData)
        m.release()
        invM.release()

        return Array(106) { i ->
            val px = (raw[i * 2] + 1f) * 96f
            val py = (raw[i * 2 + 1] + 1f) * 96f
            val ox = (invData[0] * px + invData[1] * py + invData[2]).toFloat()
            val oy = (invData[3] * px + invData[4] * py + invData[5]).toFloat()
            floatArrayOf(ox, oy)
        }
    }

    private fun predictGenderAge(
        session: OrtSession,
        inputName: String,
        imgBgr: Mat,
        bbox: FloatArray
    ): Pair<Int, String> {
        val bw = max(1f, bbox[2] - bbox[0])
        val bh = max(1f, bbox[3] - bbox[1])
        val cx = (bbox[0] + bbox[2]) * 0.5f
        val cy = (bbox[1] + bbox[3]) * 0.5f
        val scale = 96f / (max(bw, bh) * 1.5f)
        val m = Mat(2, 3, CvType.CV_64F).apply {
            put(0, 0, scale.toDouble(), 0.0, (48.0 - cx * scale))
            put(1, 0, 0.0, scale.toDouble(), (48.0 - cy * scale))
        }
        val crop = Mat()
        Imgproc.warpAffine(imgBgr, crop, m, Size(96.0, 96.0), Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(0.0, 0.0, 0.0))
        val rgb = Mat()
        Imgproc.cvtColor(crop, rgb, Imgproc.COLOR_BGR2RGB)
        val blob = matToNchwFloat(rgb, mean = 0f, std = 1f)
        crop.release()
        rgb.release()
        m.release()

        val tensor = OnnxTensor.createTensor(repo.env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 96, 96))
        val out = session.run(mapOf(inputName to tensor))
        val pred = (out[0].value as Array<FloatArray>)[0]
        tensor.close()
        out.close()

        val gender = if (pred[1] > pred[0]) "Male" else "Female"
        val age = (pred[2] * 100f).toInt().coerceIn(1, 100)
        return age to gender
    }

    private fun runDetector(
        session: OrtSession,
        imgBgr: Mat,
        inputSize: Int,
        thresh: Float,
        minBoxPx: Int
    ): List<FaceDetection> {
        val h = imgBgr.rows()
        val w = imgBgr.cols()
        val detScale = min(inputSize.toFloat() / max(1, w), inputSize.toFloat() / max(1, h))
        val newW = max(1, (w * detScale).toInt())
        val newH = max(1, (h * detScale).toInt())

        val resized = Mat()
        Imgproc.resize(imgBgr, resized, Size(newW.toDouble(), newH.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        val padded = Mat.zeros(inputSize, inputSize, CvType.CV_8UC3)
        val roi = Mat(padded, Rect(0, 0, newW, newH))
        resized.copyTo(roi)
        resized.release()
        roi.release()

        val rgb = Mat()
        Imgproc.cvtColor(padded, rgb, Imgproc.COLOR_BGR2RGB)
        val blob = matToNchwFloat(rgb, mean = 127.5f, std = 128.0f)
        padded.release()
        rgb.release()

        val inputName = session.inputNames.first()
        val tensor = OnnxTensor.createTensor(repo.env, FloatBuffer.wrap(blob), longArrayOf(1, 3, inputSize.toLong(), inputSize.toLong()))
        val results = session.run(mapOf(inputName to tensor))
        tensor.close()

        val strides = intArrayOf(8, 16, 32)
        val numAnchors = 2
        val candidates = mutableListOf<FaceDetection>()

        for (sIdx in strides.indices) {
            val stride = strides[sIdx]
            val scores = extract2D(results[sIdx].value)
            val bboxes = extract2D(results[sIdx + 3].value)
            val kps = extract2D(results[sIdx + 6].value)
            val featW = inputSize / stride
            val featH = inputSize / stride

            var row = 0
            for (y in 0 until featH) {
                for (x in 0 until featW) {
                    val anchorCx = x * stride.toFloat()
                    val anchorCy = y * stride.toFloat()
                    for (a in 0 until numAnchors) {
                        if (row >= scores.size) break
                        val sc = scores[row][0]
                        if (sc >= thresh) {
                            val x1 = (anchorCx - bboxes[row][0] * stride) / detScale
                            val y1 = (anchorCy - bboxes[row][1] * stride) / detScale
                            val x2 = (anchorCx + bboxes[row][2] * stride) / detScale
                            val y2 = (anchorCy + bboxes[row][3] * stride) / detScale
                            val bw = x2 - x1
                            val bh = y2 - y1
                            if (bw >= minBoxPx && bh >= minBoxPx) {
                                val pts5 = Array(5) { p ->
                                    floatArrayOf(
                                        (anchorCx + kps[row][p * 2] * stride) / detScale,
                                        (anchorCy + kps[row][p * 2 + 1] * stride) / detScale
                                    )
                                }
                                candidates.add(
                                    FaceDetection(
                                        bbox = floatArrayOf(
                                            x1.coerceIn(0f, w.toFloat()),
                                            y1.coerceIn(0f, h.toFloat()),
                                            x2.coerceIn(0f, w.toFloat()),
                                            y2.coerceIn(0f, h.toFloat())
                                        ),
                                        score = sc,
                                        kps5 = pts5
                                    )
                                )
                            }
                        }
                        row++
                    }
                }
            }
        }
        results.close()
        return nms(candidates, 0.40f)
    }

    @Suppress("UNCHECKED_CAST")
    private fun extract2D(value: Any?): Array<FloatArray> {
        return when (value) {
            is Array<*> -> {
                if (value.isNotEmpty() && value[0] is Array<*>) {
                    (value as Array<Array<FloatArray>>)[0]
                } else {
                    value as Array<FloatArray>
                }
            }
            else -> emptyArray()
        }
    }

    private fun nms(dets: List<FaceDetection>, iouThresh: Float): List<FaceDetection> {
        val sorted = dets.sortedByDescending { it.score }
        val keep = mutableListOf<FaceDetection>()
        for (d in sorted) {
            if (keep.none { iou(it.bbox, d.bbox) > iouThresh }) {
                keep.add(d)
            }
        }
        return keep
    }

    companion object {
        fun iou(a: FloatArray, b: FloatArray): Float {
            val x1 = max(a[0], b[0])
            val y1 = max(a[1], b[1])
            val x2 = min(a[2], b[2])
            val y2 = min(a[3], b[3])
            val inter = max(0f, x2 - x1) * max(0f, y2 - y1)
            val areaA = max(0f, a[2] - a[0]) * max(0f, a[3] - a[1])
            val areaB = max(0f, b[2] - b[0]) * max(0f, b[3] - b[1])
            return inter / (areaA + areaB - inter + 1e-6f)
        }

        fun rotateMat(src: Mat, angleDeg: Int): Mat {
            val dst = Mat()
            when (angleDeg) {
                90 -> Core.rotate(src, dst, Core.ROTATE_90_CLOCKWISE)
                180 -> Core.rotate(src, dst, Core.ROTATE_180)
                270 -> Core.rotate(src, dst, Core.ROTATE_90_COUNTERCLOCKWISE)
                else -> src.copyTo(dst)
            }
            return dst
        }

        fun matToNchwFloat(rgbMat: Mat, mean: Float, std: Float): FloatArray {
            val h = rgbMat.rows()
            val w = rgbMat.cols()
            val bytes = ByteArray(h * w * 3)
            rgbMat.get(0, 0, bytes)
            val plane = h * w
            val out = FloatArray(3 * plane)
            for (i in 0 until plane) {
                val r = (bytes[i * 3].toInt() and 0xFF).toFloat()
                val g = (bytes[i * 3 + 1].toInt() and 0xFF).toFloat()
                val b = (bytes[i * 3 + 2].toInt() and 0xFF).toFloat()
                out[i] = (r - mean) / std
                out[plane + i] = (g - mean) / std
                out[2 * plane + i] = (b - mean) / std
            }
            return out
        }
    }
}
