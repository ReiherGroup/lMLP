File Formats
============

* Placeholders '[...]' need to be replaced by the respective properties.

inputdata
---------

For each structure:

.. code-block::

   begin
   comment [comment]
   atom [x/a_0] [y/a_0] [z/a_0] [element] [atomic_class] [atomic_charge/e] [F_x/(E_h/a_0)] [F_y/(E_h/a_0)] [F_z/(E_h/a_0)]
   energy [E/E_h]
   charge [total_charge/e]
   end

* Comment lines are optional.
* One comment line stating 'comment name [unique_string_without_spaces]' or 'comment structure_id [unique_string_without_spaces]' is recommended.
* Multiple comment and atom lines are possible.
* [comment], [element], and [unique_string_without_spaces] are of type string. All other properties are of type float.
