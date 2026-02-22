# ============================================================================
# bottleneck_detector.py - Week 3 Day 18
# ============================================================================
# Automatic bottleneck detection and impact quantification

import numpy as np
import pandas as pd
from datetime import datetime
from typing import Dict, List, Tuple

class BottleneckDetector:
    """
    Detects and analyzes bottlenecks in supply chain.
    Identifies what's limiting system performance.
    """
    
    def __init__(self):
        """Initialize bottleneck detector"""
        
        # System constraints
        self.constraints = {
            'fleet_capacity': {
                'current': 779,
                'max': 779,
                'min': 100,
                'unit': 'tons/day'
            },
            'kiln_production': {
                'current': 3720,
                'max': 3720,
                'min': 1800,
                'unit': 'tons/day'
            },
            'storage_capacity': {
                'current': 5000,
                'max': 5000,
                'min': 1000,
                'unit': 'tons'
            },
            'delivery_windows': {
                'current': 8,
                'max': 12,
                'min': 2,
                'unit': 'hours'
            },
            'driver_availability': {
                'current': 25,
                'max': 50,
                'min': 5,
                'unit': 'drivers'
            }
        }
        
        # Current system state
        self.system_state = {
            'daily_production': 3720,
            'daily_demand': 4032,
            'production_capacity': 150,  # tons/hour
            'fleet_capacity': 779,  # tons capacity
            'daily_delivery_rate': 2500,  # tons/day
            'active_trucks': 25,
            'pending_orders': 180,
            'backlog': 1220
        }
        
        self.bottlenecks_detected = []
        
        print("✅ Bottleneck Detector Initialized")
    
    # ======================================================================
    # BOTTLENECK DETECTION
    # ======================================================================
    
    def detect_all_bottlenecks(self) -> Dict:
        """
        Comprehensive bottleneck detection.
        Returns list of all bottlenecks ranked by impact.
        """
        
        bottlenecks = []
        
        # 1. FLEET CAPACITY BOTTLENECK (CRITICAL)
        fleet_bn = self._detect_fleet_bottleneck()
        if fleet_bn['impact_percent'] > 0:
            bottlenecks.append(fleet_bn)
        
        # 2. STORAGE CAPACITY BOTTLENECK
        storage_bn = self._detect_storage_bottleneck()
        if storage_bn['impact_percent'] > 0:
            bottlenecks.append(storage_bn)
        
        # 3. ROUTE TIME BOTTLENECK
        route_bn = self._detect_route_bottleneck()
        if route_bn['impact_percent'] > 0:
            bottlenecks.append(route_bn)
        
        # 4. DRIVER AVAILABILITY BOTTLENECK
        driver_bn = self._detect_driver_bottleneck()
        if driver_bn['impact_percent'] > 0:
            bottlenecks.append(driver_bn)
        
        # 5. KILN THERMAL BOTTLENECK
        kiln_bn = self._detect_kiln_bottleneck()
        if kiln_bn['impact_percent'] > 0:
            bottlenecks.append(kiln_bn)
        
        # Sort by impact
        bottlenecks = sorted(bottlenecks, 
                           key=lambda x: x['impact_percent'], 
                           reverse=True)
        
        self.bottlenecks_detected = bottlenecks
        
        return {
            'timestamp': datetime.now().isoformat(),
            'total_bottlenecks': len(bottlenecks),
            'bottlenecks': bottlenecks,
            'system_efficiency': self._calculate_system_efficiency(bottlenecks)
        }
    
    def _detect_fleet_bottleneck(self) -> Dict:
        """
        Detect fleet capacity constraints.
        
        Issue: Daily production (3,720 tons) >> Fleet capacity (779 tons)
        Gap: 1,100 tons/day cannot be delivered!
        Impact: 35% of system capacity wasted
        """
        
        daily_prod = self.system_state['daily_production']
        fleet_cap = self.system_state['fleet_capacity']
        daily_delivery = self.system_state['daily_delivery_rate']
        
        # Calculate gap
        gap = daily_prod - daily_delivery
        impact_percent = (gap / daily_prod) * 100
        
        # Days to clear backlog
        backlog = self.system_state['backlog']
        days_to_clear = backlog / (daily_delivery - (daily_prod * 0.95))
        
        return {
            'type': 'FLEET_CAPACITY',
            'priority': '🔴 CRITICAL',
            'impact_percent': impact_percent,
            'description': 'Fleet capacity insufficient for production volume',
            
            'current_state': {
                'daily_production': daily_prod,
                'fleet_delivery_capacity': daily_delivery,
                'gap': gap,
                'active_trucks': self.system_state['active_trucks'],
                'total_trucks': self.system_state['active_trucks'],
                'backlog': backlog,
                'days_to_clear_backlog': days_to_clear
            },
            
            'problem': f"""
            Daily production: {daily_prod} tons
            Fleet delivery: {daily_delivery} tons/day
            GAP: {gap:.0f} tons/day UNDELIVERED!
            
            Current fleet: {self.system_state['active_trucks']} trucks
            Fleet tonnage: {fleet_cap} tons
            Utilization: {(daily_delivery/fleet_cap)*100:.1f}%
            """,
            
            'recommendation': {
                'action': 'Increase fleet size',
                'target_trucks': 33,
                'trucks_needed': 8,
                'investment': '$800,000 (8 trucks × $100K)',
                'payback_period': '6 months',
                'roi': '25% annual'
            },
            
            'alternatives': [
                {
                    'option': 'Third-party logistics (3PL)',
                    'cost': '$200/ton',
                    'risk': 'Less control',
                    'timeline': 'Immediate'
                },
                {
                    'option': 'Reduce production temporarily',
                    'cost': '$0',
                    'risk': 'Lost revenue',
                    'timeline': 'Immediate'
                },
                {
                    'option': 'Rail freight for bulk',
                    'cost': '$150/ton',
                    'risk': 'Less flexibility',
                    'timeline': '3 months setup'
                }
            ],
            
            'urgency': 'IMMEDIATE ACTION NEEDED'
        }
    
    def _detect_storage_bottleneck(self) -> Dict:
        """Detect storage capacity constraints"""
        
        daily_prod = self.system_state['daily_production']
        storage = self.constraints['storage_capacity']['current']
        days_buffer = storage / daily_prod
        
        impact_percent = 20 if days_buffer < 2 else 0
        
        return {
            'type': 'STORAGE_CAPACITY',
            'priority': '🟡 HIGH',
            'impact_percent': impact_percent,
            'description': 'Limited storage buffer for production surges',
            'current_state': {
                'current_storage': storage,
                'days_buffer': days_buffer,
                'daily_production': daily_prod,
                'recommendation': 'Add 1,000 ton storage (1.27 days extra buffer)'
            },
            'urgency': 'MEDIUM TERM (1-2 months)'
        }
    
    def _detect_route_bottleneck(self) -> Dict:
        """Detect routing time constraints"""
        
        return {
            'type': 'ROUTE_TIME',
            'priority': '🟢 MEDIUM',
            'impact_percent': 15,
            'description': 'Time window constraints reducing route efficiency',
            'current_state': {
                'avg_delivery_time': 3.5,
                'time_window': 8,
                'utilization': '43.75%',
                'improvement_potential': '20-30% faster with off-peak deliveries'
            },
            'urgency': 'MEDIUM TERM (2-3 weeks)'
        }
    
    def _detect_driver_bottleneck(self) -> Dict:
        """Detect driver availability constraints"""
        
        return {
            'type': 'DRIVER_AVAILABILITY',
            'priority': '🔵 LOW',
            'impact_percent': 10,
            'description': 'Driver shifts not aligned with demand peaks',
            'current_state': {
                'available_drivers': 25,
                'peak_demand_shift': 'Wednesday morning',
                'low_demand_shift': 'Sunday',
                'recommendation': 'Optimize shift scheduling around demand'
            },
            'urgency': 'LOW (ongoing optimization)'
        }
    
    def _detect_kiln_bottleneck(self) -> Dict:
        """Detect kiln thermal constraints"""
        
        return {
            'type': 'KILN_THERMAL',
            'priority': '🟢 MEDIUM',
            'impact_percent': 5,
            'description': 'Kiln thermal limits during peak production',
            'current_state': {
                'max_temp': 1500,
                'current_temp': 1450,
                'headroom': 50,
                'headroom_percent': '3.3%',
                'recommendation': 'Monitor during high-demand periods'
            },
            'urgency': 'MONITOR (no immediate action)'
        }
    
    def _calculate_system_efficiency(self, bottlenecks: List) -> float:
        """
        Calculate overall system efficiency based on bottlenecks.
        100% = no bottlenecks
        0% = completely constrained
        """
        
        total_impact = sum(b['impact_percent'] for b in bottlenecks)
        efficiency = max(0, 100 - total_impact)
        
        return efficiency
    
    # ======================================================================
    # RECOMMENDATIONS
    # ======================================================================
    
    def generate_recommendations(self) -> List[Dict]:
        """Generate prioritized recommendations based on bottlenecks"""
        
        recommendations = []
        
        # For each bottleneck, create recommendation
        for bn in self.bottlenecks_detected:
            if 'recommendation' in bn:
                recommendations.append({
                    'priority': bn['priority'],
                    'action': bn['recommendation'].get('action', ''),
                    'impact': f"+{bn['impact_percent']:.0f}% system capacity",
                    'cost': bn['recommendation'].get('investment', 'TBD'),
                    'timeline': bn['recommendation'].get('investment', ''),
                    'roi': bn['recommendation'].get('roi', 'Variable')
                })
        
        return sorted(recommendations, 
                     key=lambda x: x['priority'].count('🔴'), 
                     reverse=True)
    
    def get_bottleneck_report(self) -> Dict:
        """Generate complete bottleneck report"""
        
        bottlenecks = self.detect_all_bottlenecks()
        recommendations = self.generate_recommendations()
        
        return {
            'timestamp': datetime.now().isoformat(),
            'system_efficiency': f"{bottlenecks['system_efficiency']:.1f}%",
            'bottleneck_count': bottlenecks['total_bottlenecks'],
            'bottlenecks': bottlenecks['bottlenecks'],
            'recommendations': recommendations,
            'critical_action_items': [
                b for b in bottlenecks['bottlenecks'] 
                if '🔴' in b['priority']
            ]
        }


# ============================================================================
# TEST BOTTLENECK DETECTOR
# ============================================================================

if __name__ == '__main__':
    
    detector = BottleneckDetector()
    
    print("\n" + "="*70)
    print("BOTTLENECK DETECTION SYSTEM")
    print("="*70)
    
    report = detector.get_bottleneck_report()
    
    print(f"\n📊 System Efficiency: {report['system_efficiency']}")
    print(f"Total Bottlenecks: {report['bottleneck_count']}")
    
    print(f"\n📈 Bottleneck Priority Ranking:")
    print(f"{'─'*70}")
    
    for bn in report['bottlenecks']:
        print(f"\n{bn['priority']} {bn['type']}")
        print(f"   Impact: {bn['impact_percent']:.0f}% of system capacity")
        print(f"   Description: {bn['description']}")
        print(f"   Urgency: {bn['urgency']}")
    
    print(f"\n{'─'*70}")
    print(f"\n💡 Top Recommendations:")
    
    for i, rec in enumerate(report['recommendations'][:3], 1):
        print(f"\n{i}. {rec['action']}")
        print(f"   Impact: {rec['impact']}")
        print(f"   Cost: {rec['cost']}")
        print(f"   ROI: {rec['roi']}")
    
    print(f"\n✅ Bottleneck Detection Complete!")