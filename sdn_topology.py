from mininet.net import Mininet
from mininet.node import RemoteController, OVSSwitch
from mininet.cli import CLI
from mininet.log import setLogLevel, info
from mininet.topo import Topo

class AdvancedAITopology(Topo):
    """
    Simulates a multi-node structural network natively mapping 
    to the autonomous Ryu Controller AI.
    """
    def build(self):
        # Add 3 Virtual End-User Hosts (representing computers on the network)
        h1 = self.addHost('h1', ip='10.0.0.1/24')
        h2 = self.addHost('h2', ip='10.0.0.2/24')
        h3 = self.addHost('h3', ip='10.0.0.3/24')

        # Add 2 OpenFlow Switches (representing the routing hardware)
        s1 = self.addSwitch('s1', protocols='OpenFlow13')
        s2 = self.addSwitch('s2', protocols='OpenFlow13')

        # Wire Host 1 and Host 2 into Switch 1
        self.addLink(h1, s1)
        self.addLink(h2, s1)

        # Wire the two hardware switches together
        self.addLink(s1, s2)

        # Wire Host 3 into Switch 2
        self.addLink(h3, s2)

def run_sdn():
    setLogLevel('info')
    
    info('*** Building the physical AI SDN Topology layer...\n')
    topo = AdvancedAITopology()
    
    info('*** Connecting uplink to Ryu Controller AI (Port 6633)\n')
    # Initializes the network, hooking exclusively to the Ryu python engine
    net = Mininet(topo=topo, controller=lambda name: RemoteController(name, ip='127.0.0.1', port=6633), switch=OVSSwitch)
    
    info('*** Booting up the OpenFlow switch hardware...\n')
    net.start()
    
    info('\n*** \U0001f30d NETWORK IS LIVE! Dropping to Mininet Command Line... \n')
    info('*** (Try typing: pingall)\n')
    CLI(net)
    
    info('*** Shutting down the network topology...\n')
    net.stop()

if __name__ == '__main__':
    run_sdn()
