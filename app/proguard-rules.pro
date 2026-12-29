# Keep ONNX Runtime JNI classes & native callbacks intact under R8
-keep class ai.onnxruntime.** { *; }
-dontwarn ai.onnxruntime.**

# Keep OpenCV JNI classes & native callbacks intact under R8
-keep class org.opencv.** { *; }
-dontwarn org.opencv.**

# Keep AndroidX / Compose runtime & reflection metadata
-keepattributes *Annotation*,Signature,InnerClasses,EnclosingMethod,SourceFile,LineNumberTable
-renamesourcefileattribute VeriSightKYC

# Keep model enums & state classes cleanly accessible to Compose/reflection
-keepclassmembers enum com.nitinjugal.kycstack.** {
    public static **[] values();
    public static ** valueOf(java.lang.String);
}

# Strip verbose debug logs in release builds
-assumenosideeffects class android.util.Log {
    public static boolean isLoggable(java.lang.String, int);
    public static int v(...);
    public static int d(...);
}
