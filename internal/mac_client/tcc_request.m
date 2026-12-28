#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ApplicationServices/ApplicationServices.h>
#import <AVFoundation/AVFoundation.h>
#include <stdio.h>

int main(int argc, const char * argv[]) {
    @autoreleasepool {
        printf("=== 1. Requesting Microphone Access ===\n");
        dispatch_semaphore_t sem = dispatch_semaphore_create(0);
        [AVCaptureDevice requestAccessForMediaType:AVMediaTypeAudio completionHandler:^(BOOL granted) {
            printf("Microphone granted callback: %d\n", granted ? 1 : 0);
            dispatch_semaphore_signal(sem);
        }];
        dispatch_semaphore_wait(sem, dispatch_time(DISPATCH_TIME_NOW, (int64_t)(15 * NSEC_PER_SEC)));

        printf("=== 2. Requesting Accessibility / PostEvents ===\n");
        NSDictionary *axOpts = @{(__bridge NSString *)kAXTrustedCheckOptionPrompt: @YES};
        Boolean axOk = AXIsProcessTrustedWithOptions((__bridge CFDictionaryRef)axOpts);
        bool postOk = CGRequestPostEventAccess();
        printf("Accessibility: %d, PostEvents: %d\n", axOk ? 1 : 0, postOk ? 1 : 0);

        printf("=== 3. Requesting Screen Recording ===\n");
        bool screenOk = CGRequestScreenCaptureAccess();
        printf("ScreenRecording: %d\n", screenOk ? 1 : 0);

        printf("=== 4. Requesting Input Monitoring ===\n");
        bool listenOk = CGRequestListenEventAccess();
        printf("InputMonitoring: %d\n", listenOk ? 1 : 0);

        printf("\n=== Current Status Summary ===\n");
        printf("ScreenRecording: %d\n", CGPreflightScreenCaptureAccess() ? 1 : 0);
        printf("Accessibility:   %d\n", AXIsProcessTrusted() ? 1 : 0);
        printf("PostEvents:      %d\n", CGPreflightPostEventAccess() ? 1 : 0);
        printf("InputMonitoring: %d\n", CGPreflightListenEventAccess() ? 1 : 0);
        printf("Microphone:      %ld (3=authorized)\n", (long)[AVCaptureDevice authorizationStatusForMediaType:AVMediaTypeAudio]);
    }
    return 0;
}
