package com.example.emotiondetection.utils
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
import android.media.Image
import androidx.camera.core.ImageProxy
import org.opencv.android.Utils
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.imgproc.Imgproc
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
object ImageUtils {
    private const val PROCESSING_WIDTH = 480
    private const val PROCESSING_HEIGHT = 360
    fun imageProxyToGrayMat(imageProxy: ImageProxy): Mat {
        val image = imageProxy.image ?: throw IllegalStateException("ImageProxy image is null")
        val yPlane = image.planes[0]
        val yBuffer = yPlane.buffer
        val width = image.width
        val height = image.height
        val rowStride = yPlane.rowStride
        val grayMat = Mat(height, width, CvType.CV_8UC1)
        val yBytes = ByteArray(yBuffer.remaining())
        yBuffer.get(yBytes)
        if (rowStride == width) {
            grayMat.put(0, 0, yBytes)
        } else {
            for (row in 0 until height) {
                grayMat.put(row, 0, yBytes, row * rowStride, width)
            }
        }
        return grayMat
    }
    fun imageProxyToMatFast(imageProxy: ImageProxy): Mat {
        val image = imageProxy.image ?: throw IllegalStateException("ImageProxy image is null")
        val grayMat = imageProxyToGrayMat(imageProxy)
        val rgbaMat = Mat()
        Imgproc.cvtColor(grayMat, rgbaMat, Imgproc.COLOR_GRAY2RGBA)
        val scaledMat = Mat()
        val targetSize = org.opencv.core.Size(PROCESSING_WIDTH.toDouble(), PROCESSING_HEIGHT.toDouble())
        Imgproc.resize(rgbaMat, scaledMat, targetSize)
        grayMat.release()
        rgbaMat.release()
        return scaledMat
    }
    fun imageProxyToBitmap(imageProxy: ImageProxy): Bitmap {
        val image = imageProxy.image ?: throw IllegalStateException("ImageProxy image is null")
        val yuvImage = imageToYuvImage(image)
        val jpegBytes = yuvImageToJpeg(yuvImage)
        return BitmapFactory.decodeByteArray(jpegBytes, 0, jpegBytes.size)
    }
    private fun imageToYuvImage(image: Image): YuvImage {
        val yBuffer = image.planes[0].buffer
        val uBuffer = image.planes[1].buffer
        val vBuffer = image.planes[2].buffer
        val ySize = yBuffer.remaining()
        val uSize = uBuffer.remaining()
        val vSize = vBuffer.remaining()
        val nv21 = ByteArray(ySize + uSize + vSize)
        yBuffer.get(nv21, 0, ySize)
        vBuffer.get(nv21, ySize, vSize)
        uBuffer.get(nv21, ySize + vSize, uSize)
        return YuvImage(nv21, ImageFormat.NV21, image.width, image.height, null)
    }
    private fun yuvImageToJpeg(yuvImage: YuvImage): ByteArray {
        val outputStream = ByteArrayOutputStream()
        yuvImage.compressToJpeg(
            Rect(0, 0, yuvImage.width, yuvImage.height),
            50, 
            outputStream
        )
        return outputStream.toByteArray()
    }
    fun bitmapToMat(bitmap: Bitmap): Mat {
        val mat = Mat()
        Utils.bitmapToMat(bitmap, mat)
        return mat
    }
    fun imageProxyToMat(imageProxy: ImageProxy): Mat {
        return imageProxyToMatFast(imageProxy)
    }
    fun rotateMat(mat: Mat, rotationDegrees: Int): Mat {
        if (rotationDegrees == 0) return mat
        val rotatedMat = Mat()
        when (rotationDegrees) {
            90 -> org.opencv.core.Core.rotate(mat, rotatedMat, org.opencv.core.Core.ROTATE_90_CLOCKWISE)
            180 -> org.opencv.core.Core.rotate(mat, rotatedMat, org.opencv.core.Core.ROTATE_180)
            270 -> org.opencv.core.Core.rotate(mat, rotatedMat, org.opencv.core.Core.ROTATE_90_COUNTERCLOCKWISE)
            else -> return mat
        }
        return rotatedMat
    }
    fun flipMatHorizontal(mat: Mat): Mat {
        val flippedMat = Mat()
        org.opencv.core.Core.flip(mat, flippedMat, 1) 
        return flippedMat
    }
    fun rgbaToGray(rgbaMat: Mat): Mat {
        val grayMat = Mat()
        Imgproc.cvtColor(rgbaMat, grayMat, Imgproc.COLOR_RGBA2GRAY)
        return grayMat
    }
    fun resizeMat(mat: Mat, width: Int, height: Int): Mat {
        val resized = Mat()
        val size = org.opencv.core.Size(width.toDouble(), height.toDouble())
        Imgproc.resize(mat, resized, size)
        return resized
    }
    fun cropMat(mat: Mat, x: Int, y: Int, width: Int, height: Int): Mat {
        val rect = org.opencv.core.Rect(x, y, width, height)
        return Mat(mat, rect)
    }
    fun matToBitmap(mat: Mat): Bitmap {
        val bitmap = Bitmap.createBitmap(mat.cols(), mat.rows(), Bitmap.Config.ARGB_8888)
        Utils.matToBitmap(mat, bitmap)
        return bitmap
    }
    fun normalizeMat(mat: Mat): Mat {
        val normalized = Mat()
        mat.convertTo(normalized, CvType.CV_32F, 1.0 / 255.0)
        return normalized
    }
    fun releaseMats(vararg mats: Mat?) {
        mats.forEach { mat ->
            mat?.release()
        }
    }
    fun preprocessFaceForModel(
        frameMat: Mat,
        faceRect: org.opencv.core.Rect
    ): FloatArray? {
        var croppedFace: Mat? = null
        var grayFace: Mat? = null
        var blurredFace: Mat? = null
        var equalizedFace: Mat? = null
        var resizedFace: Mat? = null
        var normalizedFace: Mat? = null
        try {
            val paddedRect = expandRectWithPadding(faceRect, frameMat.cols(), frameMat.rows(), 0.2f)
            if (paddedRect.width <= 0 || paddedRect.height <= 0) {
                return null
            }
            croppedFace = Mat(frameMat, paddedRect)
            grayFace = Mat()
            Imgproc.cvtColor(croppedFace, grayFace, Imgproc.COLOR_RGBA2GRAY)
            blurredFace = Mat()
            Imgproc.GaussianBlur(grayFace, blurredFace, org.opencv.core.Size(3.0, 3.0), 0.0)
            equalizedFace = Mat()
            Imgproc.equalizeHist(blurredFace, equalizedFace)
            resizedFace = Mat()
            val targetSize = org.opencv.core.Size(64.0, 64.0)
            Imgproc.resize(equalizedFace, resizedFace, targetSize, 0.0, 0.0, Imgproc.INTER_CUBIC)
            normalizedFace = Mat()
            resizedFace.convertTo(normalizedFace, CvType.CV_32F, 1.0 / 255.0)
            val floatArray = matToFloatArray(normalizedFace)
            return floatArray
        } catch (e: Exception) {
            android.util.Log.e("ImageUtils", "Error preprocessing face", e)
            return null
        } finally {
            releaseMats(croppedFace, grayFace, blurredFace, equalizedFace, resizedFace, normalizedFace)
        }
    }
    private fun expandRectWithPadding(
        rect: org.opencv.core.Rect,
        maxWidth: Int,
        maxHeight: Int,
        paddingRatio: Float
    ): org.opencv.core.Rect {
        val paddingX = (rect.width * paddingRatio).toInt()
        val paddingY = (rect.height * paddingRatio).toInt()
        var x = rect.x - paddingX
        var y = rect.y - paddingY
        var w = rect.width + (paddingX * 2)
        var h = rect.height + (paddingY * 2)
        if (x < 0) { w += x; x = 0 }
        if (y < 0) { h += y; y = 0 }
        if (x + w > maxWidth) w = maxWidth - x
        if (y + h > maxHeight) h = maxHeight - y
        w = w.coerceAtLeast(1)
        h = h.coerceAtLeast(1)
        return org.opencv.core.Rect(x, y, w, h)
    }
    private fun validateAndClampRect(
        rect: org.opencv.core.Rect,
        maxWidth: Int,
        maxHeight: Int
    ): org.opencv.core.Rect {
        val x = rect.x.coerceIn(0, maxWidth - 1)
        val y = rect.y.coerceIn(0, maxHeight - 1)
        val maxW = maxWidth - x
        val maxH = maxHeight - y
        val w = rect.width.coerceIn(1, maxW)
        val h = rect.height.coerceIn(1, maxH)
        return org.opencv.core.Rect(x, y, w, h)
    }
    private fun matToFloatArray(mat: Mat): FloatArray {
        val rows = mat.rows()
        val cols = mat.cols()
        val floatArray = FloatArray(rows * cols)
        mat.get(0, 0, floatArray)
        return floatArray
    }
    fun preprocessFaceToMat(
        frameMat: Mat,
        faceRect: org.opencv.core.Rect
    ): Mat? {
        var croppedFace: Mat? = null
        var grayFace: Mat? = null
        var resizedFace: Mat? = null
        try {
            val validRect = validateAndClampRect(faceRect, frameMat.cols(), frameMat.rows())
            if (validRect.width <= 0 || validRect.height <= 0) {
                return null
            }
            croppedFace = Mat(frameMat, validRect)
            grayFace = Mat()
            Imgproc.cvtColor(croppedFace, grayFace, Imgproc.COLOR_RGBA2GRAY)
            resizedFace = Mat()
            val targetSize = org.opencv.core.Size(64.0, 64.0)
            Imgproc.resize(grayFace, resizedFace, targetSize)
            val result = resizedFace.clone()
            return result
        } catch (e: Exception) {
            android.util.Log.e("ImageUtils", "Error preprocessing face to Mat", e)
            return null
        } finally {
            releaseMats(croppedFace, grayFace, resizedFace)
        }
    }
}
