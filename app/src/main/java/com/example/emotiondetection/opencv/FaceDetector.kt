package com.example.emotiondetection.opencv
import android.content.Context
import android.util.Log
import org.opencv.core.Mat
import org.opencv.core.MatOfRect
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import org.opencv.objdetect.CascadeClassifier
import java.io.File
import java.io.FileOutputStream
class FaceDetector(private val context: Context) {
    companion object {
        private const val TAG = "FaceDetector"
        private const val CASCADE_FILE = "haarcascade_frontalface_default.xml"
        private const val MIN_FACE_SIZE_RATIO = 0.10
        private const val MAX_FACE_SIZE_RATIO = 0.95
        private const val SCALE_FACTOR = 1.1   
        private const val MIN_NEIGHBORS = 2    
    }
    private var cascadeClassifier: CascadeClassifier? = null
    private var isInitialized = false
    fun initialize(): Boolean {
        try {
            val cascadeFile = copyAssetToInternalStorage(CASCADE_FILE)
            if (cascadeFile == null) {
                Log.e(TAG, "Failed to copy cascade file from assets")
                return false
            }
            cascadeClassifier = CascadeClassifier(cascadeFile.absolutePath)
            if (cascadeClassifier?.empty() == true) {
                Log.e(TAG, "Failed to load cascade classifier")
                cascadeClassifier = null
                return false
            }
            isInitialized = true
            Log.d(TAG, "Face detector initialized successfully")
            return true
        } catch (e: Exception) {
            Log.e(TAG, "Error initializing face detector", e)
            return false
        }
    }
    private fun copyAssetToInternalStorage(assetFileName: String): File? {
        return try {
            val inputStream = context.assets.open(assetFileName)
            val outputFile = File(context.filesDir, assetFileName)
            if (outputFile.exists()) {
                Log.d(TAG, "Cascade file already exists in internal storage")
                return outputFile
            }
            val outputStream = FileOutputStream(outputFile)
            val buffer = ByteArray(4096)
            var bytesRead: Int
            while (inputStream.read(buffer).also { bytesRead = it } != -1) {
                outputStream.write(buffer, 0, bytesRead)
            }
            inputStream.close()
            outputStream.close()
            Log.d(TAG, "Copied cascade file to: ${outputFile.absolutePath}")
            outputFile
        } catch (e: Exception) {
            Log.e(TAG, "Error copying asset file: $assetFileName", e)
            null
        }
    }
    fun detectFaces(rgbaMat: Mat): List<Rect> {
        if (!isInitialized || cascadeClassifier == null) {
            Log.w(TAG, "Face detector not initialized")
            return emptyList()
        }
        val grayMat = Mat()
        Imgproc.cvtColor(rgbaMat, grayMat, Imgproc.COLOR_RGBA2GRAY)
        Imgproc.equalizeHist(grayMat, grayMat)
        val minFaceSize = (grayMat.rows() * MIN_FACE_SIZE_RATIO).toInt()
        val maxFaceSize = (grayMat.rows() * MAX_FACE_SIZE_RATIO).toInt()
        val faces = MatOfRect()
        cascadeClassifier?.detectMultiScale(
            grayMat,                              
            faces,                                
            SCALE_FACTOR,                         
            MIN_NEIGHBORS,                        
            0,                                    
            Size(minFaceSize.toDouble(), minFaceSize.toDouble()),  
            Size(maxFaceSize.toDouble(), maxFaceSize.toDouble())   
        )
        val faceList = faces.toList()
        grayMat.release()
        faces.release()
        if (faceList.isNotEmpty()) {
            Log.d(TAG, "Detected ${faceList.size} face(s)")
        }
        return faceList
    }
    fun detectLargestFace(rgbaMat: Mat): Rect? {
        val faces = detectFaces(rgbaMat)
        if (faces.isEmpty()) {
            return null
        }
        return faces.maxByOrNull { it.width * it.height }
    }
    fun isReady(): Boolean = isInitialized && cascadeClassifier != null
    fun release() {
        cascadeClassifier = null
        isInitialized = false
        Log.d(TAG, "Face detector resources released")
    }
}
