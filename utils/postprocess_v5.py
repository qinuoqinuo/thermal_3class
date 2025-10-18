# -*- coding: utf-8 -*-
"""
后处理优化器 V5 - 智能估计太阳能板尺寸
针对训练集（近景）和推理集（远景）的巨大差异
"""

import numpy as np
import cv2


class PostProcessorV5:
    """后处理优化器 - 智能估计太阳能板尺寸"""
    
    def __init__(self, base_panel_size=200, defect_ratio_range=(0.01, 0.10)):
        """
        初始化后处理器
        
        Args:
            base_panel_size: 基准太阳能板尺寸（训练时单个板的平均边长，像素）
            defect_ratio_range: 缺陷占太阳能板的比例范围 (最小, 最大)
                               例如 (0.01, 0.10) 表示缺陷占板的 1%-10%
        """
        
        self.base_panel_size = base_panel_size
        self.base_panel_area = base_panel_size * base_panel_size
        self.defect_ratio_range = defect_ratio_range
        
        # 基于单个太阳能板的基准规则
        self.open_circuit_rules_base = {
            # 面积阈值（相对于单个太阳能板的比例）
            'min_area_ratio': 0.0025,     # 0.25% 板面积
            'max_area_ratio': 0.5,         # 50% 板面积
            'strict_area_ratio': 0.0125,   # 1.25% 板面积
            
            # 宽高比
            'min_aspect_ratio': 0.2,
            'max_aspect_ratio': 6.0,
            
            # 置信度
            'min_conf': 0.25,
            'strict_conf': 0.4,
        }
        
        print(f"✅ 智能后处理器已初始化")
        print(f"   - 基准太阳能板尺寸: {base_panel_size}×{base_panel_size} 像素")
        print(f"   - 缺陷占板比例范围: {defect_ratio_range[0]*100:.1f}%-{defect_ratio_range[1]*100:.1f}%")
        print(f"   - 最小缺陷面积: {self.open_circuit_rules_base['min_area_ratio']*100:.2f}% 板面积")
    
    def estimate_panel_size_smart(self, detections, img_width, img_height, verbose=False):
        """
        智能估计单个太阳能板的尺寸
        
        策略：
        1. 基于检测框尺寸估计（多种假设）
        2. 基于图像尺寸估计（网格假设）
        3. 综合多种估计，选择最合理的
        
        Args:
            detections: 检测结果列表
            img_width: 图像宽度
            img_height: 图像高度
            verbose: 是否打印详细信息
        
        Returns:
            float: 估计的单个太阳能板边长（像素）
        """
        
        estimates = []
        
        # 策略1：基于检测框尺寸（假设缺陷占板的 1%-10%）
        if len(detections) > 0:
            bbox_sizes = []
            for det in detections:
                x1, y1, x2, y2 = det['bbox']
                width = x2 - x1
                height = y2 - y1
                size = np.sqrt(width * height)  # 几何平均
                bbox_sizes.append(size)
            
            median_bbox_size = np.median(bbox_sizes)
            
            # 尝试不同的缺陷占比假设
            for defect_ratio in [0.01, 0.02, 0.05, 0.10]:
                estimated_panel_size = median_bbox_size / np.sqrt(defect_ratio)
                estimates.append(('bbox_' + str(int(defect_ratio*100)) + '%', estimated_panel_size))
            
            if verbose:
                print(f"   策略1 - 基于检测框尺寸:")
                print(f"      中位数检测框尺寸: {median_bbox_size:.1f} 像素")
                for name, size in estimates:
                    print(f"      假设缺陷占板 {name}: 板尺寸 = {size:.1f} 像素")
        
        # 策略2：基于图像尺寸（假设图像包含 N×M 个太阳能板）
        img_min_size = min(img_width, img_height)
        img_max_size = max(img_width, img_height)
        
        # 尝试不同的网格假设
        for grid_size in [3, 5, 10, 15, 20, 30]:
            estimated_panel_size = img_min_size / grid_size
            estimates.append(('grid_' + str(grid_size) + 'x', estimated_panel_size))
        
        if verbose:
            print(f"   策略2 - 基于图像尺寸:")
            print(f"      图像尺寸: {img_width}×{img_height}")
            for name, size in estimates[-6:]:  # 只显示网格估计
                print(f"      假设 {name} 网格: 板尺寸 = {size:.1f} 像素")
        
        # 策略3：选择最合理的估计
        # 过滤掉明显不合理的估计
        min_panel_size = img_min_size / 50   # 至少50个板（太多了）
        max_panel_size = img_min_size / 2    # 至多2个板（太少了）
        
        valid_estimates = [(name, size) for name, size in estimates 
                          if min_panel_size <= size <= max_panel_size]
        
        if len(valid_estimates) == 0:
            # 没有有效估计，使用默认值
            estimated_panel_size = self.base_panel_size
            if verbose:
                print(f"   ⚠️  没有有效估计，使用默认值: {estimated_panel_size:.1f} 像素")
        else:
            # 使用中位数（更鲁棒）
            sizes = [size for _, size in valid_estimates]
            estimated_panel_size = np.median(sizes)
            
            if verbose:
                print(f"   ✅ 有效估计数: {len(valid_estimates)}")
                print(f"   📊 中位数估计: {estimated_panel_size:.1f} 像素")
                
                # 显示估计的太阳能板数量
                num_panels_width = img_width / estimated_panel_size
                num_panels_height = img_height / estimated_panel_size
                num_panels_total = num_panels_width * num_panels_height
                print(f"   📐 估计太阳能板数量: {num_panels_width:.1f} × {num_panels_height:.1f} "
                      f"≈ {num_panels_total:.0f} 个")
        
        return estimated_panel_size
    
    def process(self, detections, img_width, img_height, verbose=False):
        """
        处理检测结果（基于太阳能板尺寸）
        
        Args:
            detections: 检测结果列表
            img_width: 当前图像宽度
            img_height: 当前图像高度
            verbose: 是否打印详细信息
        
        Returns:
            list: 过滤后的检测结果
        """
        
        if len(detections) == 0:
            return detections
        
        # 1. 智能估计单个太阳能板尺寸
        if verbose:
            print(f"\n🔍 后处理统计:")
            print(f"   图像尺寸: {img_width}×{img_height}")
        
        estimated_panel_size = self.estimate_panel_size_smart(
            detections, img_width, img_height, verbose=verbose
        )
        estimated_panel_area = estimated_panel_size * estimated_panel_size
        
        # 2. 计算缩放因子
        scale_factor = estimated_panel_area / self.base_panel_area
        
        # 3. 计算动态阈值
        rules = {
            'min_area': self.open_circuit_rules_base['min_area_ratio'] * estimated_panel_area,
            'max_area': self.open_circuit_rules_base['max_area_ratio'] * estimated_panel_area,
            'strict_area': self.open_circuit_rules_base['strict_area_ratio'] * estimated_panel_area,
            'min_aspect_ratio': self.open_circuit_rules_base['min_aspect_ratio'],
            'max_aspect_ratio': self.open_circuit_rules_base['max_aspect_ratio'],
            'min_conf': self.open_circuit_rules_base['min_conf'],
            'strict_conf': self.open_circuit_rules_base['strict_conf'],
        }
        
        if verbose:
            print(f"   估计太阳能板面积: {estimated_panel_area:.0f} 像素²")
            print(f"   缩放因子: {scale_factor:.2f}× (相对于基准板)")
            print(f"   动态阈值:")
            print(f"      - 最小面积: {rules['min_area']:.0f} 像素² "
                  f"({rules['min_area']/estimated_panel_area*100:.2f}% 板面积)")
            print(f"      - 最大面积: {rules['max_area']:.0f} 像素² "
                  f"({rules['max_area']/estimated_panel_area*100:.2f}% 板面积)")
            print(f"      - 严格面积: {rules['strict_area']:.0f} 像素² "
                  f"({rules['strict_area']/estimated_panel_area*100:.2f}% 板面积)")
            print(f"   总检测数: {len(detections)}")
        
        # 4. 分离 open_circuit 和其他类别
        open_circuit_dets = [d for d in detections if d['class'] == 'open_circuit']
        other_dets = [d for d in detections if d['class'] != 'open_circuit']
        
        if verbose:
            print(f"      - open_circuit: {len(open_circuit_dets)}")
            print(f"      - 其他类别: {len(other_dets)}")
        
        # 5. 过滤 open_circuit
        if len(open_circuit_dets) > 0:
            filtered_open_circuit = self._filter_open_circuit(
                open_circuit_dets, rules, estimated_panel_area, verbose
            )
            
            if verbose and len(filtered_open_circuit) != len(open_circuit_dets):
                print(f"   open_circuit 过滤: {len(open_circuit_dets)} → {len(filtered_open_circuit)} "
                      f"(过滤了 {len(open_circuit_dets) - len(filtered_open_circuit)} 个)")
        else:
            filtered_open_circuit = []
        
        # 6. 合并结果
        final_detections = other_dets + filtered_open_circuit
        
        if verbose:
            print(f"   最终输出: {len(final_detections)}")
        
        return final_detections
    
    def _filter_open_circuit(self, detections, rules, panel_area, verbose=False):
        """过滤 open_circuit 检测"""
        
        filtered = []
        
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
            
            if conf < rules['min_conf']:
                filter_reason = f"置信度过低 ({conf:.3f} < {rules['min_conf']})"
            elif area < rules['min_area']:
                filter_reason = f"面积过小 ({area:.0f} < {rules['min_area']:.0f}, {area/panel_area*100:.2f}% 板)"
            elif area > rules['max_area']:
                filter_reason = f"面积过大 ({area:.0f} > {rules['max_area']:.0f}, {area/panel_area*100:.2f}% 板)"
            elif aspect_ratio < rules['min_aspect_ratio'] or aspect_ratio > rules['max_aspect_ratio']:
                filter_reason = f"宽高比异常 ({aspect_ratio:.2f})"
            elif conf < rules['strict_conf'] and area < rules['strict_area']:
                filter_reason = f"置信度和面积都不够 (conf={conf:.3f}, area={area:.0f})"
            
            # 判断是否保留
            if filter_reason is None:
                filtered.append(det)
                if verbose:
                    print(f"      ✅ 保留: conf={conf:.3f}, area={area:.0f} ({area/panel_area*100:.2f}% 板), "
                          f"ratio={aspect_ratio:.2f}")
            else:
                if verbose:
                    print(f"      ❌ 过滤: {filter_reason}")
        
        return filtered


# 测试代码
if __name__ == "__main__":
    print(f"{'='*80}")
    print(f"🧪 测试智能后处理器")
    print(f"{'='*80}\n")
    
    processor = PostProcessorV5(base_panel_size=200)
    
    # 模拟场景
    scenarios = [
        {
            'name': '训练集场景（近景，15个板）',
            'img_size': (640, 640),
            'detections': [
                {'class': 'open_circuit', 'confidence': 0.65, 'bbox': [100, 100, 130, 135]},  # 30×35
                {'class': 'open_circuit', 'confidence': 0.35, 'bbox': [200, 200, 205, 205]},  # 5×5
            ]
        },
        {
            'name': '实际推理场景（远景，300个板）',
            'img_size': (4000, 3000),
            'detections': [
                {'class': 'open_circuit', 'confidence': 0.65, 'bbox': [1000, 1000, 1020, 1025]},  # 20×25
                {'class': 'open_circuit', 'confidence': 0.35, 'bbox': [2000, 2000, 2003, 2003]},  # 3×3
            ]
        },
    ]
    
    for scenario in scenarios:
        print(f"\n{'='*80}")
        print(f"📊 {scenario['name']}")
        print(f"{'='*80}")
        
        img_width, img_height = scenario['img_size']
        detections = scenario['detections']
        
        print(f"\n原始检测数: {len(detections)}")
        
        filtered = processor.process(detections, img_width, img_height, verbose=True)
        
        print(f"\n✅ 最终结果: {len(filtered)}")
    
    print(f"\n{'='*80}")
    print(f"✅ 测试完成")
    print(f"{'='*80}")

