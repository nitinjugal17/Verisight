package com.nitinjugal.kycstack

import ai.onnxruntime.OnnxTensor
import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageDecoder
import android.os.Build
import android.net.Uri
import org.opencv.android.Utils
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfPoint
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.RotatedRect
import org.opencv.core.Scalar
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import java.nio.FloatBuffer
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

class ForensicEnhancer(private val repo: ModelRepository) {

    data class DegradationProfile(
        val tags: List<String>,
        val luma: Float,
        val effectiveBlur: Float,
        val blockiness: Float,
        val maxFace: Float
    )

    data class CropBundle(
        val rawCrop: Bitmap,
        val enhancedCrop: Bitmap,
        val viewer512: Bitmap,
        val enhancedMatBgr: Mat,
        val steps: List<String>,
        val blurScore: Float
    )

    fun decodeUriUniversal(context: Context, uri: Uri): Mat {
        val bmp = if (Build.VERSION.SDK_INT >= 28) {
            val source = ImageDecoder.createSource(context.contentResolver, uri)
            ImageDecoder.decodeBitmap(source) { decoder, _, _ ->
                decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                decoder.isMutableRequired = true
            }
        } else {
            context.contentResolver.openInputStream(uri)?.use { stream ->
                BitmapFactory.decodeStream(
                    stream,
                    null,
                    BitmapFactory.Options().apply {
                        inPreferredConfig = Bitmap.Config.ARGB_8888
                        inMutable = true
                    }
                )
            } ?: throw IllegalStateException("Unable to decode image stream.")
        }
        val rgba = Mat()
        Utils.bitmapToMat(bmp, rgba)
        val bgr = Mat()
        Imgproc.cvtColor(rgba, bgr, Imgproc.COLOR_RGBA2BGR)
        rgba.release()
        bmp.recycle()
        return bgr
    }

    fun decodePreviewBitmap(context: Context, uri: Uri, maxSide: Int = 640): Bitmap? {
        return try {
            if (Build.VERSION.SDK_INT >= 28) {
                val source = ImageDecoder.createSource(context.contentResolver, uri)
                ImageDecoder.decodeBitmap(source) { decoder, info, _ ->
                    decoder.allocator = ImageDecoder.ALLOCATOR_SOFTWARE
                    val w = info.size.width
                    val h = info.size.height
                    val mx = max(w, h)
                    if (mx > maxSide) {
                        val scale = maxSide.toFloat() / mx.toFloat()
                        decoder.setTargetSize(max(1, (w * scale).roundToInt()), max(1, (h * scale).roundToInt()))
                    }
                }
            } else {
                val boundsOpts = BitmapFactory.Options().apply { inJustDecodeBounds = true }
                context.contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it, null, boundsOpts) }
                var sample = 1
                while (max(boundsOpts.outWidth / sample, boundsOpts.outHeight / sample) > maxSide) {
                    sample *= 2
                }
                context.contentResolver.openInputStream(uri)?.use {
                    BitmapFactory.decodeStream(
                        it,
                        null,
                        BitmapFactory.Options().apply { inSampleSize = sample }
                    )
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    fun matToBitmap(bgr: Mat): Bitmap {
        val rgba = Mat()
        Imgproc.cvtColor(bgr, rgba, Imgproc.COLOR_BGR2RGBA)
        val bmp = Bitmap.createBitmap(rgba.cols(), rgba.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(rgba, bmp)
        rgba.release()
        return bmp
    }

    fun extractIsolatedFacePatch(
        sourceImg: Mat,
        face: FaceDetection,
        allFaces: List<FaceDetection>?,
        scale: Float = 1.78f,
        uprightRoll: Boolean = true
    ): Mat {
        val x1 = face.bbox[0]
        val y1 = face.bbox[1]
        val x2 = face.bbox[2]
        val y2 = face.bbox[3]
        val bw = max(1f, x2 - x1)
        val bh = max(1f, y2 - y1)
        val cx = x1 + bw / 2f
        val cy = y1 + bh * 0.46f
        val boxSpan = max(bw, bh) * scale

        val working = sourceImg.clone()
        if (allFaces != null && allFaces.size > 1) {
            val h = working.rows()
            val w = working.cols()
            val tx1 = (x1 - bw * 0.08f).toInt()
            val ty1 = (y1 - bh * 0.10f).toInt()
            val tx2 = (x2 + bw * 0.08f).toInt()
            val ty2 = (y2 + bh * 0.08f).toInt()
            for (other in allFaces) {
                if (other === face || ScrfdDetector.iou(face.bbox, other.bbox) >= 0.85f) continue
                val obw = max(1f, other.bbox[2] - other.bbox[0])
                val obh = max(1f, other.bbox[3] - other.bbox[1])
                val mx1 = max(0, (other.bbox[0] - obw * 0.15f).toInt())
                val my1 = max(0, (other.bbox[1] - obh * 0.18f).toInt())
                val mx2 = min(w, (other.bbox[2] + obw * 0.15f).toInt())
                val my2 = min(h, (other.bbox[3] + obh * 0.15f).toInt())
                if (mx2 > mx1 && my2 > my1) {
                    val maskOther = Mat.zeros(h, w, CvType.CV_8UC1)
                    Imgproc.rectangle(maskOther, Point(mx1.toDouble(), my1.toDouble()), Point(mx2.toDouble(), my2.toDouble()), Scalar(255.0), -1)
                    val cx1 = max(0, tx1)
                    val cy1 = max(0, ty1)
                    val cx2 = min(w, tx2)
                    val cy2 = min(h, ty2)
                    if (cx2 > cx1 && cy2 > cy1) {
                        Imgproc.rectangle(maskOther, Point(cx1.toDouble(), cy1.toDouble()), Point(cx2.toDouble(), cy2.toDouble()), Scalar(0.0), -1)
                    }
                    if (Core.countNonZero(maskOther) > 0) {
                        Imgproc.rectangle(working, Point(mx1.toDouble(), my1.toDouble()), Point(mx2.toDouble(), my2.toDouble()), Scalar(12.0, 16.0, 24.0), -1)
                    }
                    maskOther.release()
                }
            }
        }

        var patch = extractCenteredPaddedPatch(working, cx, cy, boxSpan, boxSpan)
        working.release()

        if (uprightRoll) {
            val dx = face.kps5[1][0] - face.kps5[0][0]
            val dy = face.kps5[1][1] - face.kps5[0][1]
            val rollDeg = Math.toDegrees(atan2(dy.toDouble(), dx.toDouble()))
            if (abs(rollDeg) in 10.0..55.0) {
                val rotM = Imgproc.getRotationMatrix2D(Point(patch.cols() / 2.0, patch.rows() / 2.0), rollDeg, 1.0)
                val rotated = Mat()
                Imgproc.warpAffine(patch, rotated, rotM, patch.size(), Imgproc.INTER_LINEAR, Core.BORDER_CONSTANT, Scalar(12.0, 16.0, 24.0))
                rotM.release()
                patch.release()
                patch = rotated
            }
        }
        return patch
    }

    fun extractCenteredPaddedPatch(
        img: Mat,
        cx: Float,
        cy: Float,
        cropW: Float,
        cropH: Float,
        borderVal: Scalar = Scalar(12.0, 16.0, 24.0)
    ): Mat {
        val h = img.rows()
        val w = img.cols()
        val cw = max(4, cropW.roundToInt())
        val ch = max(4, cropH.roundToInt())
        val x1 = (cx - cw / 2f).roundToInt()
        val y1 = (cy - ch / 2f).roundToInt()
        val x2 = x1 + cw
        val y2 = y1 + ch

        val padL = max(0, -x1)
        val padT = max(0, -y1)
        val padR = max(0, x2 - w)
        val padB = max(0, y2 - h)

        return if (padL > 0 || padT > 0 || padR > 0 || padB > 0) {
            val padded = Mat()
            Core.copyMakeBorder(img, padded, padT, padB, padL, padR, Core.BORDER_CONSTANT, borderVal)
            val cropped = Mat(padded, Rect(x1 + padL, y1 + padT, cw, ch)).clone()
            padded.release()
            cropped
        } else {
            Mat(img, Rect(x1, y1, cw, ch)).clone()
        }
    }

    fun resolveTargetCropPx(
        rawPatchSide: Int,
        faceBw: Float,
        faceBh: Float,
        resolutionOption: ResolutionOption,
        defaultPx: Int = 460
    ): Pair<Int, Boolean> {
        return when (resolutionOption) {
            ResolutionOption.SKIP -> max(32, rawPatchSide) to false
            ResolutionOption.PX_240 -> 240 to (240 > rawPatchSide && max(faceBw, faceBh) < 96f)
            ResolutionOption.PX_360 -> 360 to (360 > rawPatchSide && max(faceBw, faceBh) < 96f)
            ResolutionOption.PX_460 -> 460 to (460 > rawPatchSide && max(faceBw, faceBh) < 96f)
            ResolutionOption.PX_640 -> 640 to (640 > rawPatchSide && max(faceBw, faceBh) < 96f)
            ResolutionOption.AUTO -> {
                val maxFace = max(faceBw, faceBh)
                if (maxFace < 56f) {
                    val viewable = (maxFace * 6.5f).roundToInt().coerceIn(180, 260)
                    viewable to true
                } else {
                    max(defaultPx, rawPatchSide) to (maxFace < 96f)
                }
            }
        }
    }

    fun assessDegradation(patchBgr: Mat, bw: Float, bh: Float): DegradationProfile {
        val gray = Mat()
        Imgproc.cvtColor(patchBgr, gray, Imgproc.COLOR_BGR2GRAY)
        val meanScalar = Core.mean(gray)
        val luma = meanScalar.`val`[0].toFloat()

        val lap = Mat()
        Imgproc.Laplacian(gray, lap, CvType.CV_64F)
        val lapSq = Mat()
        Core.multiply(lap, lap, lapSq)
        val lapVar = Core.mean(lapSq).`val`[0].toFloat()
        lap.release()
        lapSq.release()

        // JPEG 8x8 blocking ratio (matches desktop assess_image_degradation)
        var blockiness = 1.0f
        val h = gray.rows()
        val w = gray.cols()
        if (h >= 32 && w >= 32) {
            val gBytes = ByteArray(h * w)
            gray.get(0, 0, gBytes)
            var bSum = 0.0
            var bCnt = 0
            var iSum = 0.0
            var iCnt = 0
            for (y in 0 until h) {
                val rowOff = y * w
                for (x in 0 until w - 1) {
                    val d = abs((gBytes[rowOff + x + 1].toInt() and 0xFF) - (gBytes[rowOff + x].toInt() and 0xFF))
                    if (x % 8 == 7) {
                        bSum += d
                        bCnt++
                    } else {
                        iSum += d
                        iCnt++
                    }
                }
            }
            if (bCnt > 0 && iCnt > 0) {
                val bMean = bSum / bCnt
                val iMean = iSum / iCnt + 1e-3
                blockiness = (bMean / iMean).toFloat()
            }
        }
        gray.release()

        val maxFace = max(bw, bh)
        val tags = mutableListOf<String>()
        if (luma < 96f) tags.add("LOW_LIGHT") else if (luma > 158f) tags.add("OVER_EXPOSED")
        if (maxFace < 96f) tags.add("LOW_RESOLUTION")
        if (lapVar < 55f) tags.add("BLUR")
        if (blockiness > 1.28f) tags.add("JPEG_BLOCKING")
        if (tags.isEmpty()) tags.add("CLEAN_HIGH_RES")

        return DegradationProfile(tags, luma, lapVar, blockiness, maxFace)
    }

    fun dossierCutRemoveBackground(
        patchBgr: Mat,
        bgColor: Scalar = Scalar(34.0, 30.0, 26.0)
    ): Pair<Mat, Mat> {
        val ph = patchBgr.rows()
        val pw = patchBgr.cols()
        if (ph < 16 || pw < 16) {
            return patchBgr.clone() to Mat(ph, pw, CvType.CV_8UC1, Scalar(255.0))
        }

        val workMax = 200f
        val gScale = min(1f, workMax / max(ph, pw).toFloat())
        val gw = max(24, (pw * gScale).roundToInt())
        val gh = max(24, (ph * gScale).roundToInt())
        val small = Mat()
        if (gw != pw || gh != ph) {
            Imgproc.resize(patchBgr, small, Size(gw.toDouble(), gh.toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
        } else {
            patchBgr.copyTo(small)
        }

        val scx = gw * 0.50
        val scy = gh * 0.49
        val sbw = gw * 0.56
        val sbh = gh * 0.56

        val trimap = Mat(gh, gw, CvType.CV_8UC1, Scalar(Imgproc.GC_BGD.toDouble()))
        Imgproc.ellipse(
            trimap,
            Point(scx, scy + sbh * 0.06),
            Size(max(6.0, sbw * 0.72), max(6.0, sbh * 0.86)),
            0.0, 0.0, 360.0, Scalar(Imgproc.GC_PR_BGD.toDouble()), -1
        )
        val topBorder = max(3, (gh * 0.08).roundToInt())
        val sideBorder = max(2, (gw * 0.04).roundToInt())
        Imgproc.rectangle(trimap, Point(0.0, 0.0), Point(gw.toDouble(), topBorder.toDouble()), Scalar(Imgproc.GC_BGD.toDouble()), -1)
        Imgproc.rectangle(trimap, Point(0.0, 0.0), Point(sideBorder.toDouble(), gh.toDouble()), Scalar(Imgproc.GC_BGD.toDouble()), -1)
        Imgproc.rectangle(trimap, Point((gw - sideBorder).toDouble(), 0.0), Point(gw.toDouble(), gh.toDouble()), Scalar(Imgproc.GC_BGD.toDouble()), -1)

        Imgproc.ellipse(
            trimap,
            Point(scx, scy + sbh * 0.01),
            Size(max(4.0, sbw * 0.46), max(4.0, sbh * 0.58)),
            0.0, 0.0, 360.0, Scalar(Imgproc.GC_PR_FGD.toDouble()), -1
        )
        Imgproc.ellipse(
            trimap,
            Point(scx, scy + sbh * 0.56),
            Size(max(4.0, sbw * 0.38), max(4.0, sbh * 0.32)),
            0.0, 0.0, 360.0, Scalar(Imgproc.GC_PR_FGD.toDouble()), -1
        )

        val coreSmall = Mat.zeros(gh, gw, CvType.CV_8UC1)
        Imgproc.ellipse(
            coreSmall,
            Point(scx, scy),
            Size(max(3.0, sbw * 0.34), max(3.0, sbh * 0.42)),
            0.0, 0.0, 360.0, Scalar(255.0), -1
        )
        trimap.setTo(Scalar(Imgproc.GC_FGD.toDouble()), coreSmall)

        val bgdModel = Mat()
        val fgdModel = Mat()
        try {
            Imgproc.grabCut(small, trimap, Rect(), bgdModel, fgdModel, 3, Imgproc.GC_INIT_WITH_MASK)
        } catch (_: Throwable) {
        }
        bgdModel.release()
        fgdModel.release()
        small.release()

        val fgBin = Mat.zeros(gh, gw, CvType.CV_8UC1)
        val triData = ByteArray(gh * gw)
        trimap.get(0, 0, triData)
        val fgData = ByteArray(gh * gw)
        for (i in triData.indices) {
            val v = triData[i].toInt() and 0xFF
            if (v == Imgproc.GC_FGD || v == Imgproc.GC_PR_FGD) fgData[i] = 255.toByte()
        }
        fgBin.put(0, 0, fgData)
        trimap.release()

        val closeK = Imgproc.getStructuringElement(Imgproc.MORPH_ELLIPSE, Size(5.0, 5.0))
        Imgproc.morphologyEx(fgBin, fgBin, Imgproc.MORPH_CLOSE, closeK)
        closeK.release()

        val contours = mutableListOf<MatOfPoint>()
        val hier = Mat()
        Imgproc.findContours(fgBin, contours, hier, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
        hier.release()
        if (contours.isNotEmpty()) {
            val largestIdx = contours.indices.maxByOrNull { Imgproc.contourArea(contours[it]) } ?: 0
            fgBin.setTo(Scalar(0.0))
            Imgproc.drawContours(fgBin, contours, largestIdx, Scalar(255.0), -1)
        }
        contours.forEach { it.release() }
        fgBin.setTo(Scalar(255.0), coreSmall)
        coreSmall.release()

        val fgMask = Mat()
        if (gw != pw || gh != ph) {
            Imgproc.resize(fgBin, fgMask, Size(pw.toDouble(), ph.toDouble()), 0.0, 0.0, Imgproc.INTER_LINEAR)
        } else {
            fgBin.copyTo(fgMask)
        }
        fgBin.release()

        val featherK = if (min(ph, pw) < 120) 3.0 else max(5, (min(ph, pw) / 42) or 1).toDouble()
        Imgproc.GaussianBlur(fgMask, fgMask, Size(featherK, featherK), 0.0)

        val coreFull = Mat.zeros(ph, pw, CvType.CV_8UC1)
        Imgproc.ellipse(
            coreFull,
            Point(pw * 0.50, ph * 0.49),
            Size(max(4.0, pw * 0.56 * 0.34), max(4.0, ph * 0.56 * 0.42)),
            0.0, 0.0, 360.0, Scalar(255.0), -1
        )
        Core.max(fgMask, coreFull, fgMask)
        coreFull.release()

        val cutout = compositeWithMask(patchBgr, fgMask, bgColor)
        return cutout to fgMask
    }

    fun compositeWithMask(fg: Mat, maskU8: Mat, bgColor: Scalar): Mat {
        val h = fg.rows()
        val w = fg.cols()
        val fgBytes = ByteArray(h * w * 3)
        val mBytes = ByteArray(h * w)
        fg.get(0, 0, fgBytes)
        maskU8.get(0, 0, mBytes)
        val bBg = bgColor.`val`[0].toFloat()
        val gBg = bgColor.`val`[1].toFloat()
        val rBg = bgColor.`val`[2].toFloat()
        val outBytes = ByteArray(h * w * 3)
        for (i in 0 until h * w) {
            val a = (mBytes[i].toInt() and 0xFF) / 255f
            val inv = 1f - a
            outBytes[i * 3] = ((fgBytes[i * 3].toInt() and 0xFF) * a + bBg * inv).roundToInt().coerceIn(0, 255).toByte()
            outBytes[i * 3 + 1] = ((fgBytes[i * 3 + 1].toInt() and 0xFF) * a + gBg * inv).roundToInt().coerceIn(0, 255).toByte()
            outBytes[i * 3 + 2] = ((fgBytes[i * 3 + 2].toInt() and 0xFF) * a + rBg * inv).roundToInt().coerceIn(0, 255).toByte()
        }
        return Mat(h, w, CvType.CV_8UC3).apply { put(0, 0, outBytes) }
    }

    fun alwaysOnForensicRestore(bgrImg: Mat, fgMask: Mat? = null): Pair<Mat, List<String>> {
        val steps = mutableListOf<String>()
        val working = bgrImg.clone()
        val h = working.rows()
        val w = working.cols()
        val total = h * w

        val maskBytes = ByteArray(total)
        if (fgMask != null) {
            fgMask.get(0, 0, maskBytes)
        } else {
            maskBytes.fill(255.toByte())
        }

        // 1. Soft highlight roll-off + Skin-safe White Balance + Adaptive Gamma + Zero-DCE curve
        val bgrBytes = ByteArray(total * 3)
        working.get(0, 0, bgrBytes)

        var sumB = 0.0
        var sumG = 0.0
        var sumR = 0.0
        var sumLuma = 0.0
        var validCount = 0

        for (i in 0 until total) {
            if ((maskBytes[i].toInt() and 0xFF) <= 128) continue
            val b = bgrBytes[i * 3].toInt() and 0xFF
            val g = bgrBytes[i * 3 + 1].toInt() and 0xFF
            val r = bgrBytes[i * 3 + 2].toInt() and 0xFF
            val luma = 0.114 * b + 0.587 * g + 0.299 * r
            sumLuma += luma
            if (luma in 20.0..242.0) {
                sumB += b
                sumG += g
                sumR += r
                validCount++
            }
        }

        if (validCount >= 64) {
            val avgB = (sumB / validCount).toFloat()
            val avgG = (sumG / validCount).toFloat()
            val avgR = (sumR / validCount).toFloat()
            val avgGray = (avgB + avgG + avgR) / 3f + 1e-6f
            val gainB = (avgGray / (avgB + 1e-6f)).coerceIn(0.78f, 1.30f)
            val gainG = (avgGray / (avgG + 1e-6f)).coerceIn(0.78f, 1.30f)
            val gainR = (avgGray / (avgR + 1e-6f)).coerceIn(0.78f, 1.30f)

            val meanLuma = (sumLuma / max(1, validCount)).toFloat()
            val applyGamma = meanLuma < 96f || meanLuma > 158f
            val gamma = if (applyGamma) {
                (ln(126.0 / 255.0) / ln(meanLuma.coerceIn(16f, 240f) / 255.0)).toFloat().coerceIn(0.72f, 1.42f)
            } else 1.0f

            for (i in 0 until total) {
                if ((maskBytes[i].toInt() and 0xFF) <= 128) continue
                var b = ((bgrBytes[i * 3].toInt() and 0xFF) * gainB).coerceIn(0f, 255f)
                var g = ((bgrBytes[i * 3 + 1].toInt() and 0xFF) * gainG).coerceIn(0f, 255f)
                var r = ((bgrBytes[i * 3 + 2].toInt() and 0xFF) * gainR).coerceIn(0f, 255f)

                if (applyGamma) {
                    b = (Math.pow((b / 255.0), gamma.toDouble()) * 255.0).toFloat()
                    g = (Math.pow((g / 255.0), gamma.toDouble()) * 255.0).toFloat()
                    r = (Math.pow((r / 255.0), gamma.toDouble()) * 255.0).toFloat()
                }
                // Soft highlight shoulder roll-off
                val mx = max(b, max(g, r))
                if (mx > 232f) {
                    val targetMx = 232f + (mx - 232f) * 0.35f
                    val ratio = targetMx / mx
                    b *= ratio
                    g *= ratio
                    r *= ratio
                }
                bgrBytes[i * 3] = b.roundToInt().coerceIn(0, 255).toByte()
                bgrBytes[i * 3 + 1] = g.roundToInt().coerceIn(0, 255).toByte()
                bgrBytes[i * 3 + 2] = r.roundToInt().coerceIn(0, 255).toByte()
            }
            working.put(0, 0, bgrBytes)
            steps.add("SKIN_SAFE_WHITE_BALANCE")
            if (applyGamma) steps.add("AUTO_EXPOSURE_GAMMA_${((gamma * 100).roundToInt() / 100f)}")
        }

        // 2. LAB Natural Contrast (CLAHE 1.22, 55/45 blend) & 1.08x a*/b* Color Richness inside foreground
        val lab = Mat()
        Imgproc.cvtColor(working, lab, Imgproc.COLOR_BGR2Lab)
        val channels = mutableListOf<Mat>()
        Core.split(lab, channels)
        val clahe = Imgproc.createCLAHE(1.22, Size(6.0, 6.0))
        val lClahe = Mat()
        clahe.apply(channels[0], lClahe)
        val lMix = Mat()
        Core.addWeighted(lClahe, 0.55, channels[0], 0.45, 0.0, lMix)
        lClahe.release()
        channels[0].release()
        channels[0] = lMix

        // Boost a*/b* chroma richness gently (1.08x around neutral 128) so faces never look washed out
        for (cIdx in 1..2) {
            val chBytes = ByteArray(total)
            channels[cIdx].get(0, 0, chBytes)
            for (i in 0 until total) {
                val v = (chBytes[i].toInt() and 0xFF).toFloat()
                chBytes[i] = ((v - 128f) * 1.08f + 128f).roundToInt().coerceIn(0, 255).toByte()
            }
            channels[cIdx].put(0, 0, chBytes)
        }

        val merged = Mat()
        Core.merge(channels, merged)
        channels.forEach { it.release() }
        lab.release()

        val recBgr = Mat()
        Imgproc.cvtColor(merged, recBgr, Imgproc.COLOR_Lab2BGR)
        merged.release()

        if (fgMask != null) {
            val binMask = Mat()
            Imgproc.threshold(fgMask, binMask, 128.0, 255.0, Imgproc.THRESH_BINARY)
            recBgr.copyTo(working, binMask)
            binMask.release()
        } else {
            recBgr.copyTo(working)
        }
        recBgr.release()
        steps.add("LAB_NATURAL_CONTRAST_AND_COLOR_GRADING")
        return working to steps
    }

    fun zeroDceEnhanceLowlight(bgrImg: Mat, fgMask: Mat, fgLuma: Float): Mat {
        val h = bgrImg.rows()
        val w = bgrImg.cols()
        val total = h * w
        val bgrBytes = ByteArray(total * 3)
        val mBytes = ByteArray(total)
        bgrImg.get(0, 0, bgrBytes)
        fgMask.get(0, 0, mBytes)

        val lumaNorm = ((118f - fgLuma) / 90f).coerceIn(0.25f, 0.90f)
        for (i in 0 until total) {
            if ((mBytes[i].toInt() and 0xFF) <= 128) continue
            var b = (bgrBytes[i * 3].toInt() and 0xFF) / 255f
            var g = (bgrBytes[i * 3 + 1].toInt() and 0xFF) / 255f
            var r = (bgrBytes[i * 3 + 2].toInt() and 0xFF) / 255f
            val localLum = 0.114f * b + 0.587f * g + 0.299f * r
            val alpha = ((1f - localLum) * lumaNorm).coerceIn(0.12f, 0.85f)
            repeat(4) {
                b += alpha * b * (1f - b)
                g += alpha * g * (1f - g)
                r += alpha * r * (1f - r)
            }
            bgrBytes[i * 3] = (b * 255f).roundToInt().coerceIn(0, 255).toByte()
            bgrBytes[i * 3 + 1] = (g * 255f).roundToInt().coerceIn(0, 255).toByte()
            bgrBytes[i * 3 + 2] = (r * 255f).roundToInt().coerceIn(0, 255).toByte()
        }
        return Mat(h, w, CvType.CV_8UC3).apply { put(0, 0, bgrBytes) }
    }

    fun invSrDeblur(bgrImg: Mat, fgMask: Mat, blurScore: Float): Mat {
        val strength = ((60f - blurScore) / 60f).coerceIn(0.12f, 0.28f)
        val blurG = Mat()
        Imgproc.GaussianBlur(bgrImg, blurG, Size(0.0, 0.0), 1.1)
        val sharp = Mat()
        Core.addWeighted(bgrImg, 1.0 + strength, blurG, -strength.toDouble(), 0.0, sharp)
        blurG.release()
        val out = bgrImg.clone()
        val bin = Mat()
        Imgproc.threshold(fgMask, bin, 128.0, 255.0, Imgproc.THRESH_BINARY)
        sharp.copyTo(out, bin)
        sharp.release()
        bin.release()
        return out
    }

    fun applyGfpganViewerClarity(bgr512: Mat, fgMask512: Mat, maxFace: Float): Mat {
        val tGfp = System.currentTimeMillis()
        val session = try {
            repo.openSession("GFPGANv1.4.onnx", useNnapi = false)
        } catch (_: Throwable) {
            return bgr512.clone()
        }
        return try {
            val rgb = Mat()
            Imgproc.cvtColor(bgr512, rgb, Imgproc.COLOR_BGR2RGB)
            val blob = ScrfdDetector.matToNchwFloat(rgb, mean = 127.5f, std = 127.5f)
            rgb.release()

            val inName = session.inputNames.first()
            val tensor = OnnxTensor.createTensor(repo.env, FloatBuffer.wrap(blob), longArrayOf(1, 3, 512, 512))
            val out = session.run(mapOf(inName to tensor))
            @Suppress("UNCHECKED_CAST")
            val outArr = out[0].value as Array<Array<Array<FloatArray>>>
            tensor.close()
            out.close()

            val outBytes = ByteArray(512 * 512 * 3)
            for (y in 0 until 512) {
                for (x in 0 until 512) {
                    val idx = (y * 512 + x) * 3
                    val r = ((outArr[0][0][y][x] * 0.5f + 0.5f) * 255f).roundToInt().coerceIn(0, 255)
                    val g = ((outArr[0][1][y][x] * 0.5f + 0.5f) * 255f).roundToInt().coerceIn(0, 255)
                    val b = ((outArr[0][2][y][x] * 0.5f + 0.5f) * 255f).roundToInt().coerceIn(0, 255)
                    outBytes[idx] = b.toByte()
                    outBytes[idx + 1] = g.toByte()
                    outBytes[idx + 2] = r.toByte()
                }
            }
            val gfpMat = Mat(512, 512, CvType.CV_8UC3).apply { put(0, 0, outBytes) }
            val gfpW = if (maxFace < 48f) 0.22 else 0.35
            val blended = Mat()
            Core.addWeighted(gfpMat, gfpW, bgr512, 1.0 - gfpW, 0.0, blended)
            gfpMat.release()
            val comp = compositeWithMask(blended, fgMask512, Scalar(34.0, 30.0, 26.0))
            blended.release()
            comp
        } catch (_: Throwable) {
            repo.markSessionError("GFPGANv1.4.onnx")
            bgr512.clone()
        } finally {
            session.close()
            repo.markSessionComplete("GFPGANv1.4.onnx", System.currentTimeMillis() - tGfp)
        }
    }

    fun runRealEsrgan4x(bgrRoi: Mat, hasBlocking: Boolean = false): Mat {
        val workIn = if (hasBlocking) {
            val sm = Mat()
            Imgproc.GaussianBlur(bgrRoi, sm, Size(3.0, 3.0), 0.7)
            val mx = Mat()
            Core.addWeighted(sm, 0.30, bgrRoi, 0.70, 0.0, mx)
            sm.release()
            mx
        } else bgrRoi.clone()

        val h = workIn.rows()
        val w = workIn.cols()
        val targetW = min(1440, w * 4)
        val targetH = min(1440, h * 4)
        val lanczos4x = Mat()
        Imgproc.resize(workIn, lanczos4x, Size(targetW.toDouble(), targetH.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)

        val tEsr = System.currentTimeMillis()
        return try {
            val maxSide = max(h, w)
            val work = if (maxSide > 200) {
                val sc = 200f / maxSide.toFloat()
                val tmp = Mat()
                Imgproc.resize(workIn, tmp, Size(max(8, (w * sc).roundToInt()).toDouble(), max(8, (h * sc).roundToInt()).toDouble()), 0.0, 0.0, Imgproc.INTER_AREA)
                tmp
            } else workIn.clone()
            workIn.release()

            val rgb = Mat()
            Imgproc.cvtColor(work, rgb, Imgproc.COLOR_BGR2RGB)
            val wh = work.rows()
            val ww = work.cols()
            val blob = ScrfdDetector.matToNchwFloat(rgb, mean = 0f, std = 255f)
            work.release()
            rgb.release()

            val session = repo.openSession("real_esrgan_x4.onnx", useNnapi = false)
            val outArr: Array<Array<Array<FloatArray>>>
            try {
                val inputName = session.inputNames.first()
                val tensor = OnnxTensor.createTensor(repo.env, FloatBuffer.wrap(blob), longArrayOf(1, 3, wh.toLong(), ww.toLong()))
                val out = session.run(mapOf(inputName to tensor))
                @Suppress("UNCHECKED_CAST")
                outArr = out[0].value as Array<Array<Array<FloatArray>>>
                tensor.close()
                out.close()
            } finally {
                session.close()
                repo.markSessionComplete("real_esrgan_x4.onnx", System.currentTimeMillis() - tEsr)
            }

            val oh = outArr[0][0].size
            val ow = outArr[0][0][0].size
            val outBytes = ByteArray(oh * ow * 3)
            for (y in 0 until oh) {
                for (x in 0 until ow) {
                    val idx = (y * ow + x) * 3
                    outBytes[idx] = (outArr[0][2][y][x] * 255f).roundToInt().coerceIn(0, 255).toByte()
                    outBytes[idx + 1] = (outArr[0][1][y][x] * 255f).roundToInt().coerceIn(0, 255).toByte()
                    outBytes[idx + 2] = (outArr[0][0][y][x] * 255f).roundToInt().coerceIn(0, 255).toByte()
                }
            }
            val esrMat = Mat(oh, ow, CvType.CV_8UC3).apply { put(0, 0, outBytes) }
            val esrResized = Mat()
            if (ow != targetW || oh != targetH) {
                Imgproc.resize(esrMat, esrResized, Size(targetW.toDouble(), targetH.toDouble()), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
                esrMat.release()
            } else {
                esrMat.copyTo(esrResized)
                esrMat.release()
            }

            if (min(h, w) < 80) {
                val blended = Mat()
                Core.addWeighted(esrResized, 0.45, lanczos4x, 0.55, 0.0, blended)
                esrResized.release()
                lanczos4x.release()
                blended
            } else {
                lanczos4x.release()
                esrResized
            }
        } catch (_: Throwable) {
            lanczos4x
        }
    }

    fun buildCropBundle(
        sourceImg: Mat,
        face: FaceDetection,
        allFaces: List<FaceDetection>?,
        resolutionOption: ResolutionOption,
        enableGfpganViewer: Boolean = true
    ): CropBundle {
        val bw = max(1f, face.bbox[2] - face.bbox[0])
        val bh = max(1f, face.bbox[3] - face.bbox[1])
        val rawUnscaled = extractIsolatedFacePatch(sourceImg, face, allFaces, scale = 1.78f, uprightRoll = true)
        val (desiredPx, allowSr) = resolveTargetCropPx(max(rawUnscaled.rows(), rawUnscaled.cols()), bw, bh, resolutionOption, 460)
        val skipMode = resolutionOption == ResolutionOption.SKIP

        val deg = assessDegradation(rawUnscaled, bw, bh)
        val hasBlocking = deg.tags.contains("JPEG_BLOCKING")
        val steps = mutableListOf("DEGRADATION_${deg.tags.joinToString("_")}")

        val basePatch = if (allowSr && (deg.maxFace < 96f || (deg.effectiveBlur < 45f && deg.maxFace < 220f) || hasBlocking)) {
            val sr = runRealEsrgan4x(rawUnscaled, hasBlocking = hasBlocking)
            val lanc = Mat()
            Imgproc.resize(rawUnscaled, lanc, sr.size(), 0.0, 0.0, Imgproc.INTER_LANCZOS4)
            val mix = Mat()
            Core.addWeighted(sr, 0.55, lanc, 0.45, 0.0, mix)
            sr.release()
            lanc.release()
            steps.add(if (hasBlocking) "REALESRGAN_4X_DEBLOCK_SR" else "REALESRGAN_4X_55PCT_SR")
            if (max(mix.rows(), mix.cols()) != desiredPx) {
                val res = Mat()
                val interp = if (max(mix.rows(), mix.cols()) > desiredPx) Imgproc.INTER_AREA else Imgproc.INTER_LANCZOS4
                Imgproc.resize(mix, res, Size(desiredPx.toDouble(), desiredPx.toDouble()), 0.0, 0.0, interp)
                mix.release()
                res
            } else mix
        } else if (!skipMode && max(rawUnscaled.rows(), rawUnscaled.cols()) != desiredPx) {
            val res = Mat()
            val interp = if (max(rawUnscaled.rows(), rawUnscaled.cols()) > desiredPx) Imgproc.INTER_AREA else Imgproc.INTER_LANCZOS4
            Imgproc.resize(rawUnscaled, res, Size(desiredPx.toDouble(), desiredPx.toDouble()), 0.0, 0.0, interp)
            res
        } else {
            if (skipMode) steps.add("NATIVE_RES_UPSCALE_SKIPPED")
            rawUnscaled.clone()
        }

        val (cutPatch, fgMask) = dossierCutRemoveBackground(basePatch)
        basePatch.release()
        steps.add("DOSSIER_CUT_BG_REMOVED_PRE_ENHANCE")

        var working = cutPatch
        if (deg.tags.contains("LOW_LIGHT")) {
            val zd = zeroDceEnhanceLowlight(working, fgMask, deg.luma)
            working.release()
            working = zd
            steps.add("ZERO_DCE_CURVE_LOWLIGHT")
        }
        if (deg.tags.contains("BLUR") && !skipMode) {
            val db = invSrDeblur(working, fgMask, deg.effectiveBlur)
            working.release()
            working = db
            steps.add("INVSR_FREQ_DECONVOLUTION_DEBLUR")
        }

        val (restored, restoreSteps) = alwaysOnForensicRestore(working, fgMask)
        working.release()
        steps.addAll(restoreSteps)

        val finalEnh = if (!skipMode) {
            val blurS = Mat()
            Imgproc.GaussianBlur(restored, blurS, Size(0.0, 0.0), 0.85)
            val sharp = Mat()
            Core.addWeighted(restored, 1.18, blurS, -0.18, 0.0, sharp)
            blurS.release()
            val comp = compositeWithMask(sharp, fgMask, Scalar(34.0, 30.0, 26.0))
            sharp.release()
            restored.release()
            steps.add("POST_CUTOUT_SHARP_VIEWABLE_CLARITY")
            comp
        } else {
            restored
        }

        // Dedicated 512x512 max-visibility comparator image (optional GFPGAN clarity blend)
        var viewer512Mat = if (finalEnh.rows() != 512 || finalEnh.cols() != 512) {
            val v = Mat()
            val interp = if (max(finalEnh.rows(), finalEnh.cols()) > 512) Imgproc.INTER_AREA else Imgproc.INTER_LANCZOS4
            Imgproc.resize(finalEnh, v, Size(512.0, 512.0), 0.0, 0.0, interp)
            v
        } else finalEnh.clone()

        if (enableGfpganViewer && !skipMode && deg.maxFace < 180f) {
            val fg512 = Mat()
            Imgproc.resize(fgMask, fg512, Size(512.0, 512.0), 0.0, 0.0, Imgproc.INTER_LINEAR)
            val gfp = applyGfpganViewerClarity(viewer512Mat, fg512, deg.maxFace)
            fg512.release()
            viewer512Mat.release()
            viewer512Mat = gfp
            steps.add("GFPGAN_512_VIEWER_CLARITY")
        }

        fgMask.release()
        val rawBmp = matToBitmap(rawUnscaled)
        rawUnscaled.release()
        val enhBmp = matToBitmap(finalEnh)
        val viewerBmp = matToBitmap(viewer512Mat)
        viewer512Mat.release()

        return CropBundle(rawBmp, enhBmp, viewerBmp, finalEnh, steps, deg.effectiveBlur)
    }

    fun buildPickerThumbnail(sourceImg: Mat, face: FaceDetection, allFaces: List<FaceDetection>, resolutionOption: ResolutionOption): Bitmap {
        val bundle = buildCropBundle(sourceImg, face, allFaces, resolutionOption, enableGfpganViewer = false)
        bundle.enhancedMatBgr.release()
        bundle.rawCrop.recycle()
        bundle.viewer512.recycle()
        return bundle.enhancedCrop
    }
}
