-keep class com.uulan.app.core.UulanNative { *; }
-keep interface com.uulan.app.core.UulanCallback { *; }
-keepclassmembers class * implements com.uulan.app.core.UulanCallback { *; }

# Names and line numbers stay as they are: what a crash report says can be read without the
# mapping file of that very build. Costs 50 KB in the APK.
-dontobfuscate
-keepattributes SourceFile,LineNumberTable
