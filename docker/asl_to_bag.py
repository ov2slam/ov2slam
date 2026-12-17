#!/usr/bin/env python3
"""Convert the stereo images of a EuRoC MAV sequence in ASL format (<seq>/mav0/{cam0,cam1}) to a
rosbag with the topics of the official EuRoC bags, as expected by parameters_files/*/euroc/*.yaml:
/cam0/image_raw and /cam1/image_raw (mono8 sensor_msgs/Image).

Usage: asl_to_bag.py <seq_dir> <out.bag>
"""
import csv
import os
import sys

import cv2
import rosbag
import rospy
from sensor_msgs.msg import Image


def rows(path):
    with open(path) as f:
        for r in csv.reader(f):
            if r and not r[0].startswith('#'):
                yield r


def main():
    seq, out = sys.argv[1], sys.argv[2]
    mav = os.path.join(seq, 'mav0')
    bag = rosbag.Bag(out + '.part', 'w')
    n_img = 0
    try:
        for cam in ('cam0', 'cam1'):
            for r in rows(os.path.join(mav, cam, 'data.csv')):
                img = cv2.imread(os.path.join(mav, cam, 'data', r[1].strip()), cv2.IMREAD_GRAYSCALE)
                if img is None:
                    continue
                ns = int(r[0])
                m = Image()
                m.header.stamp = rospy.Time(ns // 1000000000, ns % 1000000000)
                m.header.frame_id = cam
                m.height, m.width = img.shape
                m.encoding = 'mono8'
                m.step = img.shape[1]
                m.data = img.tobytes()
                bag.write('/%s/image_raw' % cam, m, m.header.stamp)
                n_img += 1
    finally:
        bag.close()
    os.rename(out + '.part', out)
    print('[asl_to_bag] %s: %d images -> %s' % (seq, n_img, out))


if __name__ == '__main__':
    main()
