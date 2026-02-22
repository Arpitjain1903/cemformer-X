# ============================================================================
# safety_alerts.py - Week 3 Day 18
# ============================================================================
# Real-time safety monitoring and alert system

import numpy as np
import pandas as pd
from enum import Enum
from datetime import datetime
from typing import Dict, List

class AlertLevel(Enum):
    """Alert severity levels"""
    GREEN = "✓ SAFE"
    YELLOW = "⚠️ CAUTION"
    ORANGE = "⚠️⚠️ WARNING"
    RED = "🚨 DANGER"
    
    def __lt__(self, other):
        if self.__class__ is other.__class__:
            order = {self.GREEN: 0, self.YELLOW: 1, self.ORANGE: 2, self.RED: 3}
            return order[self] < order[other]
        return NotImplemented
        
    def __gt__(self, other):
        if self.__class__ is other.__class__:
            order = {self.GREEN: 0, self.YELLOW: 1, self.ORANGE: 2, self.RED: 3}
            return order[self] > order[other]
        return NotImplemented

class SafetyAlertSystem:
    """
    Real-time safety monitoring.
    Detects constraint violations.
    Escalates alerts to humans.
    Maintains audit trail.
    """
    
    def __init__(self):
        """Initialize safety system"""
        
        # Constraint definitions
        self.constraints = {
            'kiln_speed': {'min': 3.0, 'max': 5.0, 'unit': 'RPM'},
            'kiln_temp': {'min': 1400, 'max': 1500, 'unit': '°C'},
            'c3s_content': {'min': 24, 'max': 75, 'unit': '%'},
            'feed_rate': {'min': 100, 'max': 200, 'unit': 'tph'},
            'truck_capacity': {'min': 0, 'max': 36, 'unit': 'tons'},
            'delivery_time': {'min': 0, 'max': 8, 'unit': 'hours'},
            'distance': {'min': 0, 'max': 500, 'unit': 'km'}
        }
        
        # Alert thresholds (% of limit)
        self.thresholds = {
            'GREEN': (0, 80),      # 0-80% of limit = SAFE
            'YELLOW': (80, 90),    # 80-90% = CAUTION
            'ORANGE': (90, 100),   # 90-100% = WARNING
            'RED': (100, 200)      # >100% = DANGER
        }
        
        # Active alerts
        self.active_alerts = []
        self.alert_history = []
        
        print("✅ Safety Alert System Initialized")
    
    # ======================================================================
    # MANUFACTURING SAFETY CHECKS
    # ======================================================================
    
    def check_kiln_safety(self, speed: float, temp: float, 
                         c3s: float, feed: float) -> Dict:
        """Check manufacturing constraints"""
        
        alerts = []
        
        # Speed check
        speed_alert = self._check_constraint('kiln_speed', speed)
        if speed_alert['level'] != AlertLevel.GREEN:
            alerts.append(speed_alert)
        
        # Temperature check
        temp_alert = self._check_constraint('kiln_temp', temp)
        if temp_alert['level'] != AlertLevel.GREEN:
            alerts.append(temp_alert)
        
        # C3S check
        c3s_alert = self._check_constraint('c3s_content', c3s)
        if c3s_alert['level'] != AlertLevel.GREEN:
            alerts.append(c3s_alert)
        
        # Feed rate check
        feed_alert = self._check_constraint('feed_rate', feed)
        if feed_alert['level'] != AlertLevel.GREEN:
            alerts.append(feed_alert)
        
        # Determine overall status
        max_level = max([a['level'] for a in alerts], 
                       default=AlertLevel.GREEN)
        
        return {
            'system': 'MANUFACTURING',
            'timestamp': datetime.now().isoformat(),
            'overall_status': max_level.value,
            'alerts': alerts,
            'action_required': max_level in [AlertLevel.ORANGE, AlertLevel.RED]
        }
    
    def _check_constraint(self, constraint_name: str, 
                         current_value: float) -> Dict:
        """Check single constraint against thresholds"""
        
        constraint = self.constraints[constraint_name]
        min_val = constraint['min']
        max_val = constraint['max']
        range_size = max_val - min_val
        
        # Calculate utilization percentage
        if current_value < min_val:
            utilization = -50  # Below minimum
            alert_level = AlertLevel.RED
            status = "BELOW MINIMUM"
        elif current_value > max_val:
            utilization = 150  # Above maximum
            alert_level = AlertLevel.RED
            status = "ABOVE MAXIMUM"
        else:
            # Percentage of available range used
            utilization = ((current_value - min_val) / range_size) * 100
            
            # Determine alert level
            if utilization < self.thresholds['GREEN'][1]:
                alert_level = AlertLevel.GREEN
                status = "SAFE"
            elif utilization < self.thresholds['YELLOW'][1]:
                alert_level = AlertLevel.YELLOW
                status = "CAUTION"
            elif utilization < self.thresholds['ORANGE'][1]:
                alert_level = AlertLevel.ORANGE
                status = "WARNING"
            else:
                alert_level = AlertLevel.RED
                status = "DANGER"
        
        return {
            'constraint': constraint_name,
            'current_value': current_value,
            'min': min_val,
            'max': max_val,
            'unit': constraint['unit'],
            'utilization_percent': utilization,
            'level': alert_level,
            'status': status,
            'action': self._get_action_for_level(alert_level, constraint_name)
        }
    
    def _get_action_for_level(self, level: AlertLevel, 
                             constraint: str) -> str:
        """Get recommended action for alert level"""
        
        if level == AlertLevel.GREEN:
            return "No action needed"
        elif level == AlertLevel.YELLOW:
            return f"Monitor {constraint} closely"
        elif level == AlertLevel.ORANGE:
            return f"Reduce {constraint} to safe level"
        elif level == AlertLevel.RED:
            return f"⚠️ IMMEDIATE ACTION: {constraint} out of bounds!"
        
        return ""
    
    # ======================================================================
    # LOGISTICS SAFETY CHECKS
    # ======================================================================
    
    def check_logistics_safety(self, distance: float, 
                              delivery_time: float,
                              truck_load: float) -> Dict:
        """Check logistics constraints"""
        
        alerts = []
        
        # Distance check
        dist_alert = self._check_constraint('distance', distance)
        if dist_alert['level'] != AlertLevel.GREEN:
            alerts.append(dist_alert)
        
        # Delivery time check
        time_alert = self._check_constraint('delivery_time', delivery_time)
        if time_alert['level'] != AlertLevel.GREEN:
            alerts.append(time_alert)
        
        # Truck load check (assume 36 ton capacity)
        load_alert = self._check_constraint('truck_capacity', truck_load)
        if load_alert['level'] != AlertLevel.GREEN:
            alerts.append(load_alert)
        
        # Overall status
        max_level = max([a['level'] for a in alerts], 
                       default=AlertLevel.GREEN)
        
        return {
            'system': 'LOGISTICS',
            'timestamp': datetime.now().isoformat(),
            'overall_status': max_level.value,
            'alerts': alerts,
            'action_required': max_level in [AlertLevel.ORANGE, AlertLevel.RED]
        }
    
    # ======================================================================
    # ALERT MANAGEMENT
    # ======================================================================
    
    def log_alert(self, alert: Dict) -> None:
        """Log alert to history for audit trail"""
        
        self.active_alerts.append(alert)
        self.alert_history.append({
            'timestamp': datetime.now(),
            'alert': alert,
            'status': 'ACTIVE'
        })
    
    def acknowledge_alert(self, alert_id: int, 
                         acknowledged_by: str,
                         action_taken: str) -> None:
        """Human acknowledges and responds to alert"""
        
        if alert_id < len(self.active_alerts):
            alert = self.active_alerts.pop(alert_id)
            
            self.alert_history.append({
                'timestamp': datetime.now(),
                'alert': alert,
                'status': 'ACKNOWLEDGED',
                'acknowledged_by': acknowledged_by,
                'action_taken': action_taken
            })
    
    def get_alert_report(self) -> Dict:
        """Get complete alert status report"""
        
        return {
            'timestamp': datetime.now().isoformat(),
            'active_alerts': len(self.active_alerts),
            'total_alerts_today': len(self.alert_history),
            'alerts': self.active_alerts,
            'history': self.alert_history[-10:]  # Last 10 alerts
        }


# ============================================================================
# TEST SAFETY ALERT SYSTEM
# ============================================================================

if __name__ == '__main__':
    
    safety = SafetyAlertSystem()
    
    print("\n" + "="*70)
    print("SAFETY ALERT SYSTEM TEST")
    print("="*70)
    
    # Test manufacturing safety
    print("\n🏭 MANUFACTURING SAFETY CHECK:")
    
    mfg_status = safety.check_kiln_safety(
        speed=4.8,      # Close to 5.0 max
        temp=1480,      # Close to 1500 max
        c3s=63,         # Safe range
        feed=155        # Safe range
    )
    
    print(f"\nOverall Status: {mfg_status['overall_status']}")
    print(f"Alerts: {len(mfg_status['alerts'])}")
    
    for alert in mfg_status['alerts']:
        print(f"\n⚠️ {alert['constraint']}: {alert['status']}")
        print(f"   Value: {alert['current_value']} {alert['unit']}")
        print(f"   Range: [{alert['min']}-{alert['max']}]")
        print(f"   Utilization: {alert['utilization_percent']:.1f}%")
        print(f"   Action: {alert['action']}")
    
    # Test logistics safety
    print(f"\n\n🚚 LOGISTICS SAFETY CHECK:")
    
    log_status = safety.check_logistics_safety(
        distance=450,       # Safe but high
        delivery_time=7.5,  # Close to 8 hour limit
        truck_load=34       # Close to 36 ton limit
    )
    
    print(f"\nOverall Status: {log_status['overall_status']}")
    print(f"Alerts: {len(log_status['alerts'])}")
    
    for alert in log_status['alerts']:
        print(f"\n⚠️ {alert['constraint']}: {alert['status']}")
        print(f"   Value: {alert['current_value']} {alert['unit']}")
        print(f"   Utilization: {alert['utilization_percent']:.1f}%")
    
    print(f"\n\n✅ Safety Alert System Test Complete!")