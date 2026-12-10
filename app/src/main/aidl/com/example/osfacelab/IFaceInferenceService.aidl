package com.example.osfacelab;

import android.os.Bundle;

interface IFaceInferenceService {
    int getServicePid();
    String runScrfdStaticTest();
   Bundle detectFrame(in byte[] jpeg, boolean register);
   String deleteTemplate();
}