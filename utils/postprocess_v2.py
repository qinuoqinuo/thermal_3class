# -*- coding: utf-8 -*-
"""
后处理优化器 V2 - 只针对 open_circuit
专注于减少 open_circuit 的误检，不影响其他类别
"""

import numpy as np


class PostProcessorV2:
    """后处理优化器 - 只处理 open_circuit"""
    
    def __init__(self):
        """初始化后处理器"""
        
        # 只定义 open_circuit 的过滤规则
        self.open_circuit_rules = {
            'min_area': 100,           # 最小面积（像素²）
            'max_area': 50000,         # 最大面积
            'min_aspect_ratio': 0.2,   # 最小宽高比
            'max_aspect_ratio': 6.0,   # 最大宽高比
            'min_conf': 0.25,          # 最低置信度
            'strict_conf': 0.4,        # 严格模式的置信度阈值
            'strict_area': 500,        # 严格模式的面积阈值
        }
        
        print(f"✅ 后处理器已初始化（只处理 open_circuit）")
        print(f"   - 最小面积: {self.open_circuit_rules['min_area']}")
        print(f"   - 最大宽高比: {self.open_circuit_rules['max_aspect_ratio']}")
        print(f"   - 严格规则: conf<{self.open_circuit_rules['strict_conf']} and area<{self.open_circuit_rules['strict_area']}")
    
    def process(self, detections, verbose=False):
        """
        处理检测结果
        
        Args:
            detections: 检测结果列表
            verbose: 是否打印详细信息
        
        Returns:
            list: 过滤后的检测结果
        """
        
        if len(detections) == 0:
            return detections
        
        # 1. 分离 open_circuit 和其他类别
        open_circuit_dets = [d for d in detections if d['class'] == 'open_circuit']
        other_dets = [d for d in detections if d['class'] != 'open_circuit']
        
        if verbose:
            print(f"\n🔍 后处理统计:")
            print(f"   总检测数: {len(detections)}")
            print(f"   - open_circuit: {len(open_circuit_dets)}")
            print(f"   - 其他类别: {len(other_dets)}")
        
        # 2. 只过滤 open_circuit
        if len(open_circuit_dets) > 0:
            filtered_open_circuit = self._filter_open_circuit(open_circuit_dets, verbose)
            
            if verbose and len(filtered_open_circuit) != len(open_circuit_dets):
                print(f"   open_circuit 过滤: {len(open_circuit_dets)} → {len(filtered_open_circuit)} "
                      f"(过滤了 {len(open_circuit_dets) - len(filtered_open_circuit)} 个)")
        else:
            filtered_open_circuit = []
        
        # 3. 合并结果（其他类别不变）
        final_detections = other_dets + filtered_open_circuit
        
        if verbose:
            print(f"   最终输出: {len(final_detections)}")
        
        return final_detections
    
    def _filter_open_circuit(self, detections, verbose=False):
        """过滤 open_circuit 检测"""
        
        filtered = []
        rules = self.open_circuit_rules
        
        for det in detections:
            conf = det['confidence']
            bbox = det['bbox']
            
            # 计算bbox属性
            x1, y1, x2, y2 = bbox
            width = x2 - x1
            height = y2 - y1
            area = width * height
            aspect_ratio = max(width, height) / (min(width, height) + 1e-6)
            
            # 过滤规则
            filter_reason = None
            
            # 1. 置信度过低
            if conf < rules['min_conf']:
                filter_reason = f"置信度过低 ({conf:.3f} < {rules['min_conf']})"
            
            # 2. 面积过小
            elif area < rules['min_area']:
                filter_reason = f"面积过小 ({area:.0f} < {rules['min_area']})"
            
            # 3. 面积过大
            elif area > rules['max_area']:
                filter_reason = f"面积过大 ({area:.0f} > {rules['max_area']})"
            
            # 4. 宽高比异常
            elif aspect_ratio < rules['min_aspect_ratio'] or aspect_ratio > rules['max_aspect_ratio']:
                filter_reason = f"宽高比异常 ({aspect_ratio:.2f})"
            
            # 5. 严格规则：置信度不高且面积小
            elif conf < rules['strict_conf'] and area < rules['strict_area']:
                filter_reason = f"置信度和面积都不够 (conf={conf:.3f}, area={area:.0f})"
            
            # 判断是否保留
            if filter_reason is None:
                filtered.append(det)
                
                if verbose:
                    print(f"      ✅ 保留: conf={conf:.3f}, area={area:.0f}, ratio={aspect_ratio:.2f}")
            else:
                if verbose:
                    print(f"      ❌ 过滤: {filter_reason}")
        
        return filtered


# 测试代码
if __name__ == "__main__":
    # 测试数据
    test_detections = [
        # hotspot - 不会被过滤
        {'class': 'hotspot', 'confidence': 0.85, 'bbox': [100, 100, 200, 200]},
        {'class': 'hotspot', 'confidence': 0.30, 'bbox': [300, 300, 310, 310]},  # 小的也不过滤
        
        # diode - 不会被过滤
        {'class': 'diode', 'confidence': 0.75, 'bbox': [400, 400, 500, 500]},
        
        # open_circuit - 会被过滤
        {'class': 'open_circuit', 'confidence': 0.65, 'bbox': [10, 10, 200, 200]},  # ✅ 保留（好的）
        {'class': 'open_circuit', 'confidence': 0.35, 'bbox': [20, 20, 30, 30]},    # ❌ 过滤（太小）
        {'class': 'open_circuit', 'confidence': 0.32, 'bbox': [50, 50, 70, 75]},    # ❌ 过滤（置信度和面积都不够）
        {'class': 'open_circuit', 'confidence': 0.45, 'bbox': [100, 100, 200, 110]}, # ❌ 过滤（宽高比异常）
    ]
    
    print(f"{'='*80}")
    print(f"🧪 测试后处理器")
    print(f"{'='*80}\n")
    
    processor = PostProcessorV2()
    
    print(f"\n原始检测数: {len(test_detections)}")
    for det in test_detections:
        print(f"   {det['class']:15s} conf={det['confidence']:.2f}")
    
    filtered = processor.process(test_detections, verbose=True)
    
    print(f"\n最终结果: {len(filtered)}")
    for det in filtered:
        print(f"   {det['class']:15s} conf={det['confidence']:.2f}")
    
    print(f"\n{'='*80}")
    print(f"✅ 测试完成")
    print(f"{'='*80}")

