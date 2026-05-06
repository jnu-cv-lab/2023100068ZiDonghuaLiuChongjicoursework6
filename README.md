# 2023100068ZiDonghuaLiuChongjicoursework6
import cv2
import numpy as np

# ====================== 读取图像 ======================
img1 = cv2.imread('box.png')
img2 = cv2.imread('box_in_scene.png')
gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# ====================== 任务1 ORB特征检测 ======================
def task1_orb_detect(nfeatures=1000):
    orb = cv2.ORB_create(nfeatures=nfeatures)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    img1_kp = cv2.drawKeypoints(img1, kp1, None, (0,255,0), 0)
    img2_kp = cv2.drawKeypoints(img2, kp2, None, (0,255,0), 0)

    print("===== 任务1 输出 =====")
    print("box 关键点数量：", len(kp1))
    print("scene 关键点数量：", len(kp2))
    print("描述子维度：", des1.shape[1] if des1 is not None else "无")

    cv2.imwrite('box_kp.png', img1_kp)
    cv2.imwrite('scene_kp.png', img2_kp)
    return kp1, des1, kp2, des2

# 运行任务1（默认1000）
kp1, des1, kp2, des2 = task1_orb_detect(1000)

# ====================== 任务2 ORB特征匹配 ======================
def task2_orb_match(kp1, des1, kp2, des2):
    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = bf.match(des1, des2)
    matches = sorted(matches, key=lambda x: x.distance)

    img_match = cv2.drawMatches(img1, kp1, img2, kp2, matches[:50], None, flags=2)
    cv2.imwrite('orb_match.png', img_match)

    print("\n===== 任务2 输出 =====")
    print("总匹配数：", len(matches))
    return matches

matches = task2_orb_match(kp1, des1, kp2, des2)

# ====================== 任务3 RANSAC去误匹配 ======================
def task3_ransac_homography(kp1, kp2, matches):
    if len(matches) < 4:
        return None, None, None, 0, 0, 0

    src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1,1,2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1,1,2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    inlier_num = int(np.sum(mask))
    total = len(matches)
    ratio = inlier_num / total if total > 0 else 0

    img_ransac = cv2.drawMatches(img1, kp1, img2, kp2, matches, None, matchesMask=mask.ravel(), flags=2)
    cv2.imwrite('ransac_match.png', img_ransac)

    print("\n===== 任务3 输出 =====")
    print("Homography矩阵：\n", H)
    print("总匹配数：", total)
    print("内点数：", inlier_num)
    print("内点比例：", round(ratio,4))
    return H, mask, img_ransac, inlier_num, total, ratio

H, mask, img_ransac, in_num, total_num, in_ratio = task3_ransac_homography(kp1, kp2, matches)

# ====================== 任务4 目标定位 ======================
def task4_draw_box(H):
    h, w = gray1.shape
    pts = np.float32([[0,0],[0,h-1],[w-1,h-1],[w-1,0]]).reshape(-1,1,2)
    dst = cv2.perspectiveTransform(pts, H)
    img_res = img2.copy()
    cv2.polylines(img_res, [np.int32(dst)], True, (0,255,0), 3)
    cv2.imwrite('result.png', img_res)
    print("\n===== 任务4 输出 =====")
    print("目标定位完成，已保存 result.png")
    return img_res

if H is not None:
    task4_draw_box(H)

# ====================== 任务6 参数对比 ======================
def task6_param_test():
    params = [500,1000,2000]
    print("\n===== 任务6 参数对比 =====")
    print("nfeatures\tbox_kp\tscene_kp\tmatches\tinliers\tratio\tloc_ok")
    for n in params:
        kp1_n, des1_n, kp2_n, des2_n = task1_orb_detect(n)
        matches_n = task2_orb_match(kp1_n, des1_n, kp2_n, des2_n)
        H_n,_,_,in_n,tot_n,rat_n = task3_ransac_homography(kp1_n, kp2_n, matches_n)
        ok = "YES" if H_n is not None else "NO"
        print(f"{n}\t{len(kp1_n)}\t{len(kp2_n)}\t{len(matches_n)}\t{in_n}\t{rat_n:.4f}\t{ok}")

task6_param_test()

# ====================== 选做 SIFT ======================
def sift_test():
    try:
        sift = cv2.SIFT_create()
        kp1_s, des1_s = sift.detectAndCompute(gray1,None)
        kp2_s, des2_s = sift.detectAndCompute(gray2,None)
        bf = cv2.BFMatcher(cv2.NORM_L2)
        matches_s = bf.knnMatch(des1_s, des2_s, k=2)
        good = []
        for m,n in matches_s:
            if m.distance < 0.75*n.distance:
                good.append(m)
        H_s, mask_s = cv2.findHomography(
            np.float32([kp1_s[m.queryIdx].pt for m in good]).reshape(-1,1,2),
            np.float32([kp2_s[m.trainIdx].pt for m in good]).reshape(-1,1,2),
            cv2.RANSAC,5.0
        )
        in_s = int(np.sum(mask_s))
        tot_s = len(good)
        rat_s = in_s/tot_s
        print("\n===== SIFT 结果 =====")
        print(f"匹配数:{tot_s} 内点:{in_s} 比例:{rat_s:.4f}")
    except:
        print("\nSIFT需要opencv-contrib-python")

sift_test()

cv2.waitKey(0)
cv2.destroyAllWindows()
