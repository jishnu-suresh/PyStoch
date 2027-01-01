'''The tests with O3-HL data are left out if the data are not there, for example in a public copy of the code.'''
import os

if not os.path.exists(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'o3hl', 'low.hdf5')):
    print('No O3-HL data in tests/o3hl: the comparison with the original results is left out.')
    collect_ignore = ['test_o3hl.py', 'test_order.py', 'test_sources_and_files.py', 'test_options.py', 'test_pipeline.py', 'test_parts.py']
